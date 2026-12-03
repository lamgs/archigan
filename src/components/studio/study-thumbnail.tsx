"use client";

import { useEffect, useRef, useState } from "react";
import type { BuildingSpec } from "@/lib/contracts";
import { computeLayout, type Slab } from "@/lib/geometry";
import { loadAsset } from "@/lib/storage";

type Point = [number, number];
const project = (x: number, y: number, z: number): Point => [(x - z) * 0.866, (x + z) * 0.5 - y];

function slabRings(slab: Slab) {
  const shape = slab.shape;
  const footprint: Point[] = shape.type === "rectangle"
    ? [[-shape.width / 2, -shape.depth / 2], [shape.width / 2, -shape.depth / 2], [shape.width / 2, shape.depth / 2], [-shape.width / 2, shape.depth / 2]]
    : Array.from({ length: 24 }, (_, i) => {
      const angle = (i / 24) * 2 * Math.PI;
      return [Math.cos(angle) * shape.radius, Math.sin(angle) * shape.radius];
    });
  const sin = Math.sin(slab.rotationY);
  const cos = Math.cos(slab.rotationY);
  const world = footprint.map(([x, z]) => [slab.x + x * cos + z * sin, slab.z - x * sin + z * cos] as Point);
  const ring = (y: number) => world.map(([x, z]) => project(x, y, z));
  return { base: ring(slab.y), top: ring(slab.y + slab.height) };
}

/** Lightweight board thumbnail from the same slab layout as the interactive viewer. */
export function StudyThumbnail({ spec }: { spec: BuildingSpec }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const depth = (slab: Slab) => slab.x + slab.z + slab.y * 0.75;
    const slabs = computeLayout(spec).slabs.toSorted((a, b) => depth(a) - depth(b));
    const rings = slabs.map((slab) => ({ ...slabRings(slab), slab }));
    const points = rings.flatMap(({ base, top }) => [...base, ...top]);
    if (!points.length) return;
    const left = Math.min(...points.map(([x]) => x));
    const right = Math.max(...points.map(([x]) => x));
    const top = Math.min(...points.map(([, y]) => y));
    const bottom = Math.max(...points.map(([, y]) => y));
    const scale = Math.min((canvas.width - 86) / Math.max(1, right - left), (canvas.height - 68) / Math.max(1, bottom - top));
    const draw = (polygon: Point[], fill: string, stroke: string) => {
      ctx.beginPath();
      polygon.forEach(([x, y], index) => {
        const px = (x - (left + right) / 2) * scale + canvas.width / 2;
        const py = (y - (top + bottom) / 2) * scale + canvas.height / 2;
        if (index === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = stroke;
      ctx.stroke();
    };
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.lineJoin = "round";
    ctx.lineWidth = 1.6;
    for (const { base, top: roof, slab } of rings) {
      const material = spec.materials[slab.materialId];
      const warm = material?.kind === "clay";
      const glass = slab.glazing > 0.25;
      base.forEach((a, index) => {
        const next = (index + 1) % base.length;
        const b = base[next];
        if (b[0] >= a[0]) return;
        const face = [a, b, roof[next], roof[index]];
        draw(face, glass ? (b[1] > a[1] ? "#8599aa" : "#627d91") : (warm ? "#c49a82" : "#c8c2b9"), "#8e99a5");
      });
      draw(roof, warm ? "#f2d8c3" : "#faf6ee", "#a7a39c");
    }
  }, [spec]);
  return <canvas className="studio-node__media studio-node__massing" ref={canvasRef} width={640} height={380} role="img" aria-label="Axonometric massing thumbnail" />;
}

export function RenderThumbnail({ storageKey, alt = "Saved architectural render", reserve = false }: { storageKey: string; alt?: string; reserve?: boolean }) {
  const [image, setImage] = useState<{ key: string; url: string }>();
  useEffect(() => {
    let active = true;
    let url: string | undefined;
    void loadAsset(storageKey).then((blob) => {
      if (!active || !blob) return;
      url = URL.createObjectURL(blob);
      setImage({ key: storageKey, url });
    }).catch(() => { /* The node remains usable without its thumbnail. */ });
    return () => {
      active = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [storageKey]);
  return image?.key === storageKey
    ? <img className="studio-node__media" src={image.url} alt={alt} draggable={false} />
    : reserve ? <div className="studio-node__media" aria-hidden="true" /> : null;
}
