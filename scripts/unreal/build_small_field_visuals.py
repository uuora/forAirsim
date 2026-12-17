"""Build the small-field pawn with a centered root collision box."""
import hashlib
import json
import math
from pathlib import Path

import unreal as ue


ROOT = Path(__file__).resolve().parents[2]
DEST = '/Game/SmallFieldVisuals'
DIMENSIONS_M = json.loads((ROOT / 'configs/small_field.json').read_text(encoding='utf-8-sig'))[
    'vehicle_dimensions_m']
BUILDER_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
PAWN = '/AirSim/Blueprints/BP_FlyingPawn'
SMALL_PAWN = f'{DEST}/BP_SmallFieldPawn'
RECIPE = ROOT / '.runtime/small_field_visuals.json'


def make_material(source, name, scale, center):
    duplicate = ue.EditorAssetLibrary.duplicate_asset(source.get_path_name(), f'{DEST}/{name}')
    if not duplicate:
        raise RuntimeError(f'Cannot duplicate {source.get_path_name()}')
    if isinstance(duplicate, ue.MaterialInstanceConstant):
        parent = duplicate.get_editor_property('parent')
        ue.MaterialEditingLibrary.set_material_instance_parent(
            duplicate, make_material(parent, name + '_Base', scale, center))
    elif isinstance(duplicate, ue.Material):
        graph = ue.MaterialEditingLibrary
        pivot = graph.create_material_expression(duplicate, ue.MaterialExpressionActorPositionWS, -720, 620)
        position = graph.create_material_expression(duplicate, ue.MaterialExpressionWorldPosition, -720, 790)
        offset = graph.create_material_expression(duplicate, ue.MaterialExpressionCustom, -440, 650)
        offset.set_editor_property('output_type', ue.CustomMaterialOutputType.CMOT_FLOAT3)
        inputs = []
        for input_name in ('VertexWorld', 'PawnOrigin'):
            custom_input = ue.CustomInput()
            custom_input.set_editor_property('input_name', ue.Name(input_name))
            inputs.append(custom_input)
        offset.set_editor_property('inputs', inputs)
        # The pawn is the common pivot. Body and propeller components share its up axis.
        scale_delta = ', '.join(f'{factor - 1:.12f}' for factor in scale)
        center_offset = ', '.join(f'{value:.12f}' for value in center)
        offset.set_editor_property('code', f'''
float3 delta = VertexWorld - PawnOrigin;
float3 local = mul(delta, (float3x3)GetPrimitiveData(Parameters.PrimitiveId).WorldToLocal);
return TransformLocalVectorToWorld(Parameters, local * float3({scale_delta}))
    - mul(float3({center_offset}), (float3x3)GetPrimitiveData(Parameters.PrimitiveId).LocalToWorld);
''')
        connections = (
            graph.connect_material_expressions(position, '', offset, 'VertexWorld'),
            graph.connect_material_expressions(pivot, '', offset, 'PawnOrigin'),
        )
        if not all(connections):
            raise RuntimeError(f'Cannot connect vertex displacement on {source.get_path_name()}')
        # In UE 4.27 the editor Python enum omits the hidden WPO entry.
        ue.SystemLibrary.execute_console_command(ue.EditorLevelLibrary.get_editor_world(),
            'ke /Script/MaterialEditor.Default__MaterialEditingLibrary '
            f'ConnectMaterialProperty {offset.get_path_name()} "" MP_WorldPositionOffset')
        graph.recompile_material(duplicate)
    else:
        raise TypeError(f'Unsupported material {source.get_path_name()}')
    if not ue.EditorAssetLibrary.save_loaded_asset(duplicate, only_if_is_dirty=False):
        raise RuntimeError(f'Cannot save {duplicate.get_path_name()}')
    return duplicate


def asset_file(asset):
    path = asset.get_path_name()[len('/Game/'):].split('.')[0] + '.uasset'
    return Path(ue.Paths.convert_relative_path_to_full(ue.Paths.project_content_dir())) / path


def build_pawn(materials, asset_key):
    assets = ue.EditorAssetLibrary
    meshes = ue.EditorStaticMeshLibrary
    original_class = assets.load_blueprint_class(PAWN)
    original_root = ue.find_object(original_class, 'BodyMesh_GEN_VARIABLE')
    original_mesh = original_root.get_editor_property('static_mesh')
    mesh_path = f'{DEST}/SmallFieldBody_{asset_key}'
    mesh = (assets.load_asset(mesh_path) if assets.does_asset_exist(mesh_path)
            else assets.duplicate_asset(original_mesh.get_path_name(), mesh_path))
    meshes.remove_collisions(mesh)
    meshes.add_simple_collisions(mesh, ue.ScriptingCollisionShapeType.BOX)
    body = mesh.get_editor_property('body_setup')
    geometry = body.get_editor_property('agg_geom')
    box = geometry.get_editor_property('box_elems')[0]
    box.set_editor_property('center', ue.Vector())
    box.set_editor_property('rotation', ue.Rotator())
    for axis, size in zip('xyz', DIMENSIONS_M):
        box.set_editor_property(axis, size * 100)
    geometry.set_editor_property('box_elems', [box])
    body.set_editor_property('agg_geom', geometry)
    body.set_editor_property('collision_trace_flag', ue.CollisionTraceFlag.CTF_USE_SIMPLE_AS_COMPLEX)
    if not assets.save_loaded_asset(mesh, only_if_is_dirty=False):
        raise RuntimeError('Could not save collision mesh')

    blueprint = (assets.load_asset(SMALL_PAWN) if assets.does_asset_exist(SMALL_PAWN)
                 else assets.duplicate_asset(PAWN, SMALL_PAWN))
    pawn_class = assets.load_blueprint_class(SMALL_PAWN)
    ue.find_object(pawn_class, 'BodyMesh_GEN_VARIABLE').set_editor_property('static_mesh', mesh)
    for name, slots in materials.items():
        part = ue.find_object(pawn_class, name + '_GEN_VARIABLE')
        part.set_collision_profile_name('BlockAllDynamic' if name == 'BodyMesh' else 'NoCollision')
        for index, slot in enumerate(slots):
            part.set_material(index, assets.load_asset(slot['scaled']))
    if not assets.save_loaded_asset(blueprint, only_if_is_dirty=False):
        raise RuntimeError('Could not save the small-field pawn')
    return pawn_class, blueprint, mesh


def verify_collision(pawn_class, mesh):
    world = ue.EditorLevelLibrary.get_editor_world()
    actor = ue.EditorLevelLibrary.spawn_actor_from_class(pawn_class, ue.Vector(0, 0, 5000))
    try:
        root = actor.get_editor_property('root_component')
        if (root.get_editor_property('static_mesh') != mesh
                or str(root.get_collision_profile_name()) != 'BlockAllDynamic'
                or any(part != root and part.get_collision_enabled() != ue.CollisionEnabled.NO_COLLISION
                       for part in actor.get_components_by_class(ue.StaticMeshComponent))):
            raise RuntimeError('Invalid collision configuration on the spawned pawn')
        origin = actor.get_actor_location()
        location = [origin.x, origin.y, origin.z]
        sides = []
        for axis, size in enumerate(DIMENSIONS_M):
            hits = []
            for sign in (-1, 1):
                start = location.copy()
                start[axis] += 100 * sign
                hit = ue.SystemLibrary.line_trace_single(
                    world, ue.Vector(*start), origin, ue.TraceTypeQuery.TRACE_TYPE_QUERY1,
                    False, [], ue.DrawDebugTrace.NONE, False)
                if hit is None:
                    raise RuntimeError(f'Collision ray missed the root on axis {axis}, side {sign}')
                # UE Python exposes the native BreakHitResult as the struct's tuple.
                blocking, _, _, _, _, point, _, _, _, _, component, *_ = hit.to_tuple()
                if not blocking or component != root:
                    raise RuntimeError(f'Collision ray hit a different component on axis {axis}, side {sign}')
                offset_cm = (point.x, point.y, point.z)[axis] - location[axis]
                if not math.isclose(offset_cm, sign * 50 * size, abs_tol=.01):
                    raise RuntimeError(f'Collision ray found the wrong extent: {offset_cm} cm')
                hits.append(round(offset_cm, 4))
            sides.append(hits)
        return sides
    finally:
        ue.EditorLevelLibrary.destroy_actor(actor)


def run():
    if len(DIMENSIONS_M) != 3 or not all(math.isfinite(value) and value > 0 for value in DIMENSIONS_M):
        raise ValueError('Expected three positive drone dimensions in metres')
    actor = ue.EditorLevelLibrary.spawn_actor_from_class(
        ue.EditorAssetLibrary.load_blueprint_class(PAWN), ue.Vector(0, 0, 1000))
    recipes = {}
    materials = {}
    try:
        origin, extent = actor.get_actor_bounds(False)
        pivot = actor.get_actor_location()
        source_dimensions = [2 * value / 100 for value in (extent.x, extent.y, extent.z)]
        scale = [target / source for target, source in zip(DIMENSIONS_M, source_dimensions)]
        center = [(a - b) * k for a, b, k in zip(
            (origin.x, origin.y, origin.z), (pivot.x, pivot.y, pivot.z), scale)]
        asset_key = hashlib.sha256(json.dumps([BUILDER_SHA256, scale, center]).encode()).hexdigest()[:12]
        for mesh in actor.get_components_by_class(ue.StaticMeshComponent):
            slots = []
            for index in range(mesh.get_num_materials()):
                source = mesh.get_material(index)
                path = source.get_path_name()
                if path not in materials:
                    name = source.get_name() + '_Size_' + asset_key
                    asset_path = f'{DEST}/{name}'
                    asset = (ue.EditorAssetLibrary.load_asset(asset_path)
                             if ue.EditorAssetLibrary.does_asset_exist(asset_path)
                             else make_material(source, name, scale, center))
                    materials[path] = asset.get_path_name()
                slots.append({'original': path, 'scaled': materials[path]})
            recipes[mesh.get_name()] = slots
    finally:
        ue.EditorLevelLibrary.destroy_actor(actor)
    pawn_class, blueprint, mesh = build_pawn(recipes, asset_key)
    sides = verify_collision(pawn_class, mesh)
    asset_paths = {blueprint.get_path_name(): blueprint, mesh.get_path_name(): mesh}
    for slots in recipes.values():
        for slot in slots:
            path = slot['scaled']
            asset = ue.EditorAssetLibrary.load_asset(path)
            while asset.get_path_name().startswith(DEST + '/'):
                asset_paths[asset.get_path_name()] = asset
                if not isinstance(asset, ue.MaterialInstanceConstant):
                    break
                asset = asset.get_editor_property('parent')
    receipt = dict(dimensions_m=DIMENSIONS_M, original_dimensions_m=source_dimensions,
                   scale_xyz=scale, builder_sha256=BUILDER_SHA256, components=recipes,
                   collision=dict(shape='box', root='BodyMesh', ray_faces_cm=sides,
                                  pawn_class=pawn_class.get_path_name(), mesh=mesh.get_path_name()),
                   asset_sha256={path: hashlib.sha256(asset_file(asset).read_bytes()).hexdigest()
                                 for path, asset in sorted(asset_paths.items())})
    pending = RECIPE.with_suffix('.tmp')
    pending.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    pending.replace(RECIPE)
    ue.log('SMALL_FIELD_MATERIALS ' + json.dumps(receipt))


run()
