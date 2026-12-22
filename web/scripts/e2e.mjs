import { chromium } from "playwright-core";

const BASE = process.env.BASE_URL || "http://127.0.0.1:4321";
const executablePath = process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const browser = await chromium.launch({ executablePath, headless: true });
const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("response", (r) => { if (r.status() >= 400) errors.push(`${r.status()} ${r.url()}`); });
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });

let step = 0;
function ok(msg) { console.log(`  ✓ ${++step}. ${msg}`); }

try {
  await page.goto(`${BASE}/learn/m01/dot-product/`, { waitUntil: "networkidle" });
  await page.waitForSelector(".quiz", { timeout: 15000 });
  await page.locator(".quiz").scrollIntoViewIfNeeded();
  await page.waitForTimeout(1200);
  ok("concept page loads quiz island");

  await page.locator(".numeric-row input").fill("11");
  await page.waitForFunction(() => {
    const b = document.querySelector(".quiz-actions button");
    return b && !b.disabled;
  }, { timeout: 5000 });
  await page.getByRole("button", { name: "提交答案" }).click();
  await page.waitForSelector(".explain.good", { timeout: 5000 });
  ok("numeric answer judged correct with explanation");

  for (let k = 0; k < 2; k++) {
    await page.getByRole("button", { name: /下一题/ }).click();
    await page.waitForTimeout(200);
    if (await page.locator(".numeric-row input").count()) {
      await page.locator(".numeric-row input").fill(k === 0 ? "0.707" : "5");
    } else {
      await page.locator(".option").first().click();
    }
    await page.getByRole("button", { name: "提交答案" }).click();
    await page.waitForSelector(".explain", { timeout: 5000 });
  }
  ok("choice/numeric questions submit and show explanations");

  await page.getByRole("button", { name: /查看结果/ }).click();
  await page.waitForSelector(".quiz-result", { timeout: 5000 });
  const sourceHref = await page.locator(".quiz-result a").first().getAttribute("href");
  const sourceBase = new URL(BASE).pathname.replace(/\/$/, "");
  if (!sourceHref || !sourceHref.startsWith(sourceBase + "/learn/")) {
    throw new Error(`quiz source link is outside base: ${sourceHref}`);
  }
  ok("quiz reaches result screen and its source link respects base");

  const mark = page.getByRole("button", { name: "标记为已读" });
  if (await mark.count()) {
    await mark.click();
    await page.waitForTimeout(400);
    await page.reload({ waitUntil: "networkidle" });
    await page.waitForSelector("button:has-text('已读')", { timeout: 8000 });
    ok("read state persists across reload (IndexedDB)");
  }

  await page.goto(`${BASE}/`, { waitUntil: "networkidle" });
  await page.locator("#search-open").click();
  await page.locator("#search-input").fill("点积");
  await page.waitForSelector(".search-item", { timeout: 5000 });
  const first = await page.locator(".search-item").first().getAttribute("href");
  if (!first) throw new Error("search item has no href");
  await page.locator(".search-item").first().click();
  await page.waitForURL(/\/learn\//);
  const pathname = new URL(page.url()).pathname;
  const basePath = new URL(BASE).pathname.replace(/\/$/, "");
  if (!pathname.startsWith(basePath + "/learn/")) {
    throw new Error(`search navigated outside base: ${pathname}`);
  }
  ok(`search returns and navigates inside base: ${pathname}`);

  await page.goto(`${BASE}/review/`, { waitUntil: "networkidle" });
  await page.waitForSelector(".flashcard", { timeout: 10000 });
  await page.locator(".flashcard").click();
  const flipped = await page.locator(".flashcard.flipped").count();
  if (!flipped) throw new Error("flashcard did not flip");
  await page.getByRole("button", { name: /良好/ }).click();
  await page.waitForTimeout(300);
  ok("flashcard flips and schedules");

  await page.goto(`${BASE}/practice/m03/`, { waitUntil: "networkidle" });
  await page.waitForSelector(".quiz", { timeout: 10000 });
  ok("module practice page loads");

  await page.goto(`${BASE}/progress/`, { waitUntil: "networkidle" });
  await page.waitForSelector(".progress-grid", { timeout: 10000 });
  ok("progress dashboard reads local data");

  await page.goto(`${BASE}/learn/m01/orthogonal-projection/`, { waitUntil: "networkidle" });
  const imgOk = await page.locator(".figure-card img").first().evaluate((el) => el.complete && el.naturalWidth > 0);
  if (!imgOk) throw new Error("generated figure did not load");
  ok("generated SVG figure loads");

  const mermaidRoutes = [
    "/modules/m01/",
    "/learn/m03/four-fundamental-subspaces/",
    "/learn/m09/markov-chain/",
    "/learn/m11/token-embedding/",
  ];
  for (const route of mermaidRoutes) {
    await page.goto(`${BASE}${route}`, { waitUntil: "networkidle" });
    await page.waitForSelector(".mermaid svg", { timeout: 10000 });
    const kinds = await page.evaluate(() =>
      [...document.querySelectorAll(".mermaid svg")].map((s) => s.getAttribute("aria-roledescription"))
    );
    if (kinds.includes("error")) throw new Error(`Mermaid 渲染报错：${route}`);
  }
  ok("Mermaid diagrams render without parse errors");

  await page.goto(`${BASE}/learn/m04/linear-systems-geometry/`, { waitUntil: "networkidle" });
  const fracScale = await page.evaluate(() => {
    const small = document.querySelector(".mfrac .sizing");
    const katex = small?.closest(".katex");
    if (!small || !katex) return null;
    return parseFloat(getComputedStyle(small).fontSize) / parseFloat(getComputedStyle(katex).fontSize);
  });
  if (!(fracScale && fracScale < 0.8)) throw new Error(`KaTeX 字号未正确缩放（ratio=${fracScale}），CSS 与标记版本可能不匹配`);
  ok("KaTeX fraction is typeset at script size");

  await page.goto(`${BASE}/atlas/`, { waitUntil: "networkidle" });
  const conceptCount = await page.locator(".km-concept").count();
  if (conceptCount !== 103) throw new Error(`knowledge map expected 103 concepts, got ${conceptCount}`);
  const lessonCount = await page.locator(".lesson-card").count();
  if (lessonCount !== 61) throw new Error(`atlas expected 61 lessons, got ${lessonCount}`);
  await page.goto(`${BASE}/atlas/dot-product/`, { waitUntil: "networkidle" });
  await page.waitForSelector(".scene", { timeout: 10000 });
  if ((await page.locator(".scene").getAttribute("data-focus")) !== "pair") throw new Error("atlas lesson did not start at pair");
  await page.keyboard.press("ArrowRight");
  await page.waitForTimeout(150);
  if ((await page.locator(".scene").getAttribute("data-focus")) !== "shadow") throw new Error("atlas arrow key did not advance scene");
  await page.locator(".atlas-dot").last().click();
  await page.waitForTimeout(150);
  await page.locator(".atlas-option").nth(1).click();
  await page.getByRole("button", { name: "提交判断" }).click();
  await page.waitForSelector(".atlas-success", { timeout: 5000 });
  await page.reload({ waitUntil: "networkidle" });
  await page.waitForSelector(".atlas-success", { timeout: 5000 });
  ok("atlas knowledge map lists 103 concepts; lesson steps, checkpoint and progress persist");

  await page.goto(`${BASE}/atlas/whitening/`, { waitUntil: "networkidle" });
  await page.waitForSelector(".scene", { timeout: 10000 });
  const whiteningClass = await page.locator(".scene").getAttribute("class");
  if (!whiteningClass?.includes("dist-mode-whitening")) throw new Error(`whitening scene mode missing: ${whiteningClass}`);
  await page.locator(".atlas-dot").nth(4).click();
  await page.waitForTimeout(150);
  if ((await page.locator(".scene").getAttribute("data-focus")) !== "transform") throw new Error("whitening scene did not follow focus");
  ok("new distribution scene mode and lesson focus work");

  await page.goto(`${BASE}/atlas/eigenvalue/`, { waitUntil: "networkidle" });
  await page.waitForSelector(".scene", { timeout: 10000 });
  if (!(await page.locator(".scene").getAttribute("class"))?.includes("scene--eigen")) throw new Error("eigen scene missing");
  await page.locator(".atlas-dot").last().click();
  await page.waitForTimeout(120);
  if ((await page.locator(".scene").getAttribute("data-focus")) !== "diagonal") throw new Error("eigen scene did not reach diagonal");
  await page.goto(`${BASE}/atlas/tensor-shapes/`, { waitUntil: "networkidle" });
  await page.waitForSelector(".scene", { timeout: 10000 });
  if (!(await page.locator(".scene").getAttribute("class"))?.includes("scene--tensor")) throw new Error("tensor scene missing");
  await page.locator(".atlas-dot").last().click();
  await page.waitForTimeout(120);
  if ((await page.locator(".scene").getAttribute("data-focus")) !== "einsum") throw new Error("tensor scene did not reach einsum");
  ok("new linear-algebra and tensor scenes switch focuses");

  await page.goto(`${BASE}/atlas/mamba-ssm/`, { waitUntil: "networkidle" });
  await page.waitForSelector(".scene", { timeout: 10000 });
  if (!(await page.locator(".scene").getAttribute("class"))?.includes("scene--state")) throw new Error("state scene missing");
  await page.locator(".atlas-dot").last().click();
  await page.waitForTimeout(120);
  if ((await page.locator(".scene").getAttribute("data-focus")) !== "memory") throw new Error("state scene did not reach memory");
  await page.goto(`${BASE}/atlas/norms-distance/`, { waitUntil: "networkidle" });
  await page.waitForSelector(".scene", { timeout: 10000 });
  if (!(await page.locator(".scene").getAttribute("class"))?.includes("scene--norm")) throw new Error("norm scene missing");
  await page.locator(".atlas-dot").last().click();
  await page.waitForTimeout(120);
  if ((await page.locator(".scene").getAttribute("data-focus")) !== "result") throw new Error("norm scene did not reach result");
  ok("new norm and state scenes switch focuses");

  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`${BASE}/atlas/`, { waitUntil: "networkidle" });
  const atlasOverflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  if (atlasOverflow > 1) throw new Error(`atlas page overflows on mobile by ${atlasOverflow}px`);
  ok("atlas page has no horizontal overflow on mobile");

  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`${BASE}/learn/m01/dot-product/`, { waitUntil: "networkidle" });
  await page.locator("#menu-btn").click();
  const open = await page.evaluate(() => document.body.classList.contains("sidebar-open"));
  if (!open) throw new Error("mobile sidebar did not open");
  ok("mobile sidebar opens");

  if (errors.length) {
    console.log("\nBrowser errors:");
    for (const e of errors.slice(0, 10)) console.log("  -", e);
    process.exitCode = 1;
  } else {
    console.log(`\n✓ E2E ${step} checks passed, no console/page errors`);
  }
} finally {
  await browser.close();
}
