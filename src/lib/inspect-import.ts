import { Box3, LoadingManager, Mesh, Texture, Vector3, type Object3D } from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { IMPORT_LIMITS, type ImportKind } from "./import-assets";
import { countObjectTriangles, MESH_LIMITS } from "./limits";

export function disposeImportedModel(root: Object3D) {
  const textures = new Set<Texture>();
  const bitmaps = new Set<ImageBitmap>();
  root.traverse((object) => {
    if (!(object instanceof Mesh)) return;
    object.geometry.dispose();
    for (const material of Array.isArray(object.material) ? object.material : [object.material]) {
      for (const value of Object.values(material)) {
        if (value instanceof Texture) textures.add(value);
      }
      material.dispose();
    }
  });
  for (const texture of textures) {
    if (typeof ImageBitmap !== "undefined" && texture.image instanceof ImageBitmap) bitmaps.add(texture.image);
    texture.dispose();
  }
  bitmaps.forEach((bitmap) => bitmap.close());
}

async function glbMetadata(file: Blob) {
  const buffer = await file.arrayBuffer();
  const header = new DataView(buffer);
  if (buffer.byteLength < 24 || header.getUint32(0, true) !== 0x46546c67 || header.getUint32(4, true) !== 2 || header.getUint32(8, true) !== buffer.byteLength || header.getUint32(16, true) !== 0x4e4f534a) {
    throw new Error("Choose a valid glTF 2.0 binary (.glb) file.");
  }
  const jsonSize = header.getUint32(12, true);
  const document = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(new Uint8Array(buffer, 20, jsonSize)));
  if (document.asset?.version !== "2.0" || !Array.isArray(document.nodes) || document.nodes.length > 5000) {
    throw new Error("The GLB needs a glTF 2.0 scene with at most 5,000 nodes.");
  }
  if ([...(document.buffers ?? []), ...(document.images ?? [])].some((entry) => "uri" in entry)) {
    throw new Error("Export a self-contained GLB with embedded buffers and images.");
  }

  const manager = new LoadingManager();
  manager.setURLModifier((url) => {
    if (url.startsWith("blob:")) return url;
    throw new Error("GLB assets must be embedded in the file.");
  });
  const gltf = await new GLTFLoader(manager).parseAsync(buffer, "");
  try {
    const triangles = countObjectTriangles(gltf.scene);
    const size = new Box3().setFromObject(gltf.scene).getSize(new Vector3()).toArray();
    if (!triangles || size.some((dimension) => !Number.isFinite(dimension)) || Math.max(...size) === 0) {
      throw new Error("The GLB needs visible mesh geometry.");
    }
    if (triangles > MESH_LIMITS.maxHostedTriangles) throw new Error("This GLB exceeds Sift’s 1.5 million triangle preview limit.");
    const rootIndices = document.scenes?.[document.scene ?? 0]?.nodes ?? [];
    const parts: string[] = rootIndices.flatMap((index: number) => {
      const name = document.nodes[index]?.name;
      return typeof name === "string" && name.trim() ? [name.trim().slice(0, 160)] : [];
    });
    return { units: "m", dimensions: size, triangles, parts, bytes: file.size };
  } finally {
    disposeImportedModel(gltf.scene);
  }
}

async function imageMetadata(file: Blob) {
  const bytes = new Uint8Array(await file.slice(0, 12).arrayBuffer());
  const ascii = String.fromCharCode(...bytes);
  const isPng = ascii.startsWith("\x89PNG\r\n\x1a\n");
  const isJpeg = bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255;
  const isWebp = ascii.startsWith("RIFF") && ascii.slice(8, 12) === "WEBP";
  if (!isPng && !isJpeg && !isWebp) throw new Error("Choose a PNG, JPEG or WebP image.");
  const mimeType = isPng ? "image/png" : isJpeg ? "image/jpeg" : "image/webp";
  const bitmap = await createImageBitmap(file);
  try {
    if (bitmap.width * bitmap.height > 24_000_000) throw new Error("Reference images are limited to 24 megapixels.");
    return { width: bitmap.width, height: bitmap.height, bytes: file.size, mimeType };
  } finally {
    bitmap.close();
  }
}

export async function inspectImport(kind: ImportKind, file: Blob) {
  if (file.size > IMPORT_LIMITS[kind]) throw new Error(`This file exceeds the ${IMPORT_LIMITS[kind] / 1024 / 1024} MB import limit.`);
  return kind === "model-glb" ? glbMetadata(file) : imageMetadata(file);
}
