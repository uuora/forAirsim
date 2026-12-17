const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL, fileURLToPath } = require("node:url");
const { chromium } = require(process.argv[2]);
const root = path.resolve("outputs/small_field_g3_pilot_20261216");
const routes = ["random-3via-10", "random-3via-07", "random-3via-02"];
(async () => {
  const browser = await chromium.launch({
    executablePath:"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    headless:true, args:["--enable-unsafe-swiftshader","--use-angle=swiftshader"]
  });
  const page = await browser.newPage({viewport:{width:1280,height:900}});
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("requestfailed", req => errors.push(req.url() + " " + req.failure().errorText));
  try {
    for (const rel of ["index.html", ...routes.map(r => r + "/index.html")]) {
      await page.goto(pathToFileURL(path.resolve(root,rel)).href);
      const links = await page.locator("a[href]").evaluateAll(items => items.map(a => a.href));
      if (links.some(link => !fs.existsSync(fileURLToPath(link)))) throw Error("Missing file link on " + rel);
      if (rel !== "index.html") {
        await page.waitForSelector("html[data-charts-ready=true]",{state:"attached",timeout:15000});
        const count = await page.locator(".js-plotly-plot").count();
        if (count !== 7) throw Error("Invalid chart count " + count);
        await page.locator("#clock").fill("3");
        await page.waitForFunction(() => document.querySelector("#time").textContent === "3.00 s");
        await page.locator("#groups input").nth(1).uncheck();
        await page.waitForFunction(() => document.querySelector("#scene").data[3].visible === false);
        await page.locator("#rate").selectOption("2");
        await page.locator("#play").click();
        await page.waitForFunction(() => Number(document.querySelector("#clock").value) > 3.05);
        await page.locator("#play").click();
        await page.waitForFunction(() => document.querySelector("#play").textContent === "播放");
      }
      console.log("Verified",rel);
    }
    if (errors.length) throw Error(errors.join("\n"));
  } finally {
    await browser.close();
  }
})().catch(err=>{console.error(err);process.exitCode=1;});
