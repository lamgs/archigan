import { readFile } from "node:fs/promises";
import { expect, test } from "@playwright/test";
import { boxGlb, EVIDENCE, openSavedProject, savedBadge, selectNode } from "./helpers";

const hero = 'article[aria-label="Imported model node"]';
const loadedMesh = '.preview-panel__canvas[data-mesh-ready="true"] canvas';
const fixture = "public/studies/oblique-courtyard.glb";
const topImage = "public/studies/oblique-courtyard-top.webp";

test("the courtyard opens as a reference-led board and restores assets and camera", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: /Oblique Courtyard Study/ }).click();
  await expect(page.locator(`${hero} img`)).toBeVisible();
  await expect(page.getByRole("heading", { name: "Courtyard from above" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Low oblique view" })).toBeVisible();
  await expect(page.locator(".react-flow__edge")).toHaveCount(1);
  await page.screenshot({ path: `${EVIDENCE}/40-courtyard-board.png` });

  await page.locator(hero).getByRole("button", { name: "Top", exact: true }).click();
  await expect(page.locator(loadedMesh)).toBeVisible();
  await expect(page.getByRole("group", { name: "Camera preset" }).getByRole("button", { name: "Top" })).toHaveAttribute("aria-pressed", "true");
  const [file] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "GLB", exact: true }).click()]);
  expect(file.suggestedFilename()).toBe("oblique-courtyard.glb");
  expect((await readFile(await file.path())).equals(await readFile(fixture))).toBe(true);
  await savedBadge(page);

  await page.reload();
  await page.route("**/studies/**", (route) => route.abort());
  await openSavedProject(page);
  await expect(page.locator(`${hero} img`)).toBeVisible();
  await page.getByRole("button", { name: "3D preview" }).click();
  await expect(page.locator(loadedMesh)).toBeVisible();
  await expect(page.getByRole("group", { name: "Camera preset" }).getByRole("button", { name: "Top" })).toHaveAttribute("aria-pressed", "true");
});

test("file import rejects invalid geometry and restores a user reference and mesh", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "New project" }).click();
  const modelInput = page.getByLabel("GLB model file");
  await modelInput.setInputFiles({ name: "bad.glb", mimeType: "model/gltf-binary", buffer: Buffer.from("invalid") });
  await expect(page.locator(".canvas-import-error")).toContainText("valid glTF 2.0");
  await expect(page.locator(hero)).toHaveCount(0);
  await page.getByLabel("Reference image file").setInputFiles(topImage);
  await selectNode(page, "Reference");
  await page.getByLabel("Reference role").selectOption("Style reference");
  await modelInput.setInputFiles({ name: "assembly.glb", mimeType: "model/gltf-binary", buffer: boxGlb() });
  await expect(page.locator(hero)).toContainText("View and export");
  await expect(page.locator(".react-flow__edge")).toHaveCount(1);
  await savedBadge(page);

  await page.reload();
  await openSavedProject(page);
  await expect(page.getByText("Style reference", { exact: true })).toBeVisible();
  await expect(page.locator('article[aria-label="Reference node"] img')).toBeVisible();
  await page.getByRole("button", { name: "3D preview" }).click();
  await expect(page.locator(loadedMesh)).toBeVisible();
});

test("the courtyard study exposes mesh inspection and export on a phone", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await page.getByRole("button", { name: /Oblique Courtyard Study/ }).click();
  await expect(page.locator(`${hero} img`)).toBeVisible();
  await expect.poll(async () => (await page.locator(hero).boundingBox())?.width ?? 0).toBeGreaterThan(240);
  await expect(page.getByRole("button", { name: "Import GLB model" })).toBeInViewport();
  await page.screenshot({ path: `${EVIDENCE}/41-courtyard-phone.png` });
  await page.locator(hero).getByRole("button", { name: "Open 3D" }).click();
  await expect(page.locator(loadedMesh)).toBeVisible();
  await page.getByRole("button", { name: "GLB", exact: true }).scrollIntoViewIfNeeded();
  await expect(page.getByRole("button", { name: "GLB", exact: true })).toBeInViewport();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});
