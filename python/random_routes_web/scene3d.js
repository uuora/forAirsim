import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

function makeRouteScene(host) {
  const renderer = new THREE.WebGLRenderer({antialias: true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.domElement.setAttribute('aria-label', '三维轨迹：参考线、实测线和航点');
  renderer.domElement.setAttribute('role', 'img');
  host.append(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#f3f8f7');
  const camera = new THREE.OrthographicCamera();
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enablePan = false;
  controls.minZoom = .65;
  controls.maxZoom = 6;
  controls.addEventListener('change', render);
  const content = new THREE.Group();
  scene.add(content);
  const center = new THREE.Vector3();
  const projection = new THREE.Vector3();
  let labels = [], tracks = [], radius = 1, width = 0, height = 0;

  function label(text, point, offset = 7) {
    const el = document.createElement('span');
    el.className = 'scene-label';
    el.textContent = text;
    host.append(el);
    labels.push({el, point, offset});
  }
  function render() {
    if (!width || !height || host.hidden) return;
    renderer.render(scene, camera);
    const used = [];
    for (const {el, point, offset} of labels) {
      projection.copy(point).project(camera);
      const px = (projection.x + 1)*width/2;
      const py = (1 - projection.y)*height/2;
      const span = el.textContent.length*8;
      const position = [[px+offset,py-offset-10], [px+offset,py+4],
                        [px-span-offset,py-offset-10], [px-span-offset,py+4]].find(([x,y]) =>
        x >= 2 && x+span <= width && y >= 2 && y+14 <= height &&
        !used.some(([u,v,w]) => x < u+w && x+span > u && Math.abs(y-v) < 14));
      el.style.visibility = position ? 'visible' : 'hidden';
      if (position) {
        const [x,y] = position;
        el.style.transform = `translate(${x}px,${y}px)`;
        used.push([x,y,span]);
      }
    }
  }
  function resize() {
    width = host.clientWidth;
    height = host.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    const span = radius*1.13, aspect = width/height;
    camera.left = -span*Math.max(1, aspect);
    camera.right = -camera.left;
    camera.bottom = -span*Math.max(1, 1/aspect);
    camera.top = -camera.bottom;
    camera.updateProjectionMatrix();
  }
  function reset() {
    camera.zoom = 1;
    camera.near = .01;
    camera.far = radius*10;
    camera.position.copy(center).addScaledVector(new THREE.Vector3(1, -1.35, 1.6).normalize(), 4*radius);
    controls.target.copy(center);
    resize();
    controls.update();
    render();
  }
  function line(points, material) {
    const result = new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), material);
    if (material.isLineDashedMaterial) result.computeLineDistances();
    return result;
  }
  function marker(point, color, size) {
    const mesh = new THREE.Mesh(new THREE.SphereGeometry(size, 12, 8), new THREE.MeshBasicMaterial({color}));
    mesh.position.copy(point);
    return mesh;
  }
  const vector = p => new THREE.Vector3(...p);
  function setRoute(waypoints, rows) {
    content.traverse(obj => { obj.geometry?.dispose(); obj.material?.dispose(); });
    content.clear();
    for (const {el} of labels) el.remove();
    labels = [];
    const way = waypoints.map(vector);
    const box = new THREE.Box3().setFromPoints(way);
    for (const {trajectory} of rows) for (const p of trajectory) {
      box.expandByPoint(new THREE.Vector3(p[1],p[2],p[3]));
      box.expandByPoint(new THREE.Vector3(p[4],p[5],p[6]));
    }
    box.min.z = Math.min(0, box.min.z);
    box.getCenter(center);
    radius = Math.max(4, box.getBoundingSphere(new THREE.Sphere()).radius);
    const size = box.getSize(new THREE.Vector3());
    const step = Math.max(size.x,size.y) > 33 ? 10 : 5;
    const floor = box.min.z;
    const x0 = step*Math.floor(box.min.x/step), x1 = step*Math.ceil(box.max.x/step);
    const y0 = step*Math.floor(box.min.y/step), y1 = step*Math.ceil(box.max.y/step);
    const lines = [];
    for (let x=x0; x<=x1; x+=step) lines.push(x,y0,floor,x,y1,floor);
    for (let y=y0; y<=y1; y+=step) lines.push(x0,y,floor,x1,y,floor);
    const grid = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(lines,3));
    content.add(new THREE.LineSegments(grid,new THREE.LineBasicMaterial({color:'#bacfcb'})));
    const origin = new THREE.Vector3(x0,y0,floor);
    const axes = [[x1,y0,floor],[x0,y1,floor],[x0,y0,Math.max(step,box.max.z)]];
    axes.forEach((xyz,i) => {
      const end = vector(xyz);
      content.add(line([origin,end],new THREE.LineBasicMaterial({color:'#668582'})));
      label(['X (m)','Y (m)','Z (m)'][i],end);
    });
    const waypointSize = radius*.012;
    way.forEach((point,i) => {
      content.add(marker(point,'#173635',waypointSize));
      content.add(line([new THREE.Vector3(point.x,point.y,floor),point],
                       new THREE.LineBasicMaterial({color:'#a1b8b3',transparent:true,opacity:.55})));
      label(i===0 ? 'S' : i===way.length-1 ? 'E' : `W${i}`,point);
    });
    tracks = rows.filter(r => r.trajectory.length).map(({id, color, trajectory}) => {
      const group = new THREE.Group();
      const actual = trajectory.map(p => new THREE.Vector3(p[1],p[2],p[3]));
      const ref = line(trajectory.map(p => new THREE.Vector3(p[4],p[5],p[6])),
        new THREE.LineDashedMaterial({color:'#647777',dashSize:radius*.025,gapSize:radius*.016,transparent:true,opacity:.52}));
      const trace = line(actual,new THREE.LineBasicMaterial({color, transparent:true, opacity:.35}));
      const trail = line(actual,new THREE.LineBasicMaterial({color}));
      const cursor = marker(actual[0],color,radius*.021);
      group.add(ref,trace,trail,cursor);
      content.add(group);
      return {id, trajectory, group, trail, cursor};
    });
    reset();
  }
  function draw(time, enabled, interpolate, rightIndex) {
    for (const {id,trajectory,group,trail,cursor} of tracks) {
      group.visible = enabled.has(id);
      if (!group.visible) continue;
      trail.geometry.setDrawRange(0, rightIndex(trajectory,time));
      cursor.visible = time <= trajectory.at(-1)[0];
      if (cursor.visible) {
        const p = interpolate(trajectory,time);
        cursor.position.set(p[1],p[2],p[3]);
      }
    }
    render();
  }
  new ResizeObserver(() => { resize(); render(); }).observe(host);
  return {setRoute, resize, reset, draw};
}

window.makeRouteScene = makeRouteScene;
