import { z } from "zod";
import { designInstruction, designSchema, type Design } from "./design.mts";

type Mass = Extract<Design["components"][number], { kind: "mass" }>;
type Study = {
  id: string;
  precedent: { project: string; url: string };
  brief: string;
  source: Design;
  revision: string;
  target: Design;
};

const mass = (id: string, x: number, y: number, width: number, depth: number, base: number, height: number): Mass =>
  ({ id, kind: "mass", x, y, width, depth, base, height });
const design = (...components: Mass[]): Design => designSchema.parse({ version: 1, units: "m", components });

const lowerWest = mass("west-bar", 0, 0, 6, 24, 0, 6);
const lowerEast = mass("east-bar", 18, 0, 6, 24, 0, 6);
const north = mass("north-bar", 0, 18, 24, 6, 6, 6);
const south = mass("south-bar", 0, 0, 24, 6, 6, 6);

const shed = mass("shed", 0, 0, 16, 16, 0, 8);
const tower = mass("tower", 28, 0, 10, 16, 0, 18);
const bridge = mass("bridge", 16, 6, 12, 4, 4, 2);

const classrooms = mass("classrooms", 0, 0, 20, 8, 0, 3);
const canopy = mass("canopy", -2, -2, 24, 12, 4, 0.4);

export const studies: Study[] = [
  {
    id: "cross-stacked-court",
    precedent: { project: "The Interlace", url: "https://buro-os.com/projects/the-interlace" },
    brief: "Design four 24 by 6 m bars, each 6 m high. At grade put two bars along y starting at (0,0) and (18,0), named west-bar and east-bar. At elevation 6 m cross them with two bars along x from (0,18) and (0,0), named north-bar and south-bar.",
    source: design(lowerWest, lowerEast, north, south),
    revision: "Move only south-bar 2 m toward positive y. Keep its elevation and dimensions, the other bars, and the clear vertical opening between x=6 and x=18, y=8 and y=18.",
    target: design(lowerWest, lowerEast, north, { ...south, y: 2 }),
  },
  {
    id: "linked-workshops",
    precedent: { project: "SESC Pompéia", url: "https://www.archdaily.com/pt/01-153205/classicos-da-arquitetura-sesc-pompeia-slash-lina-bo-bardi" },
    brief: "Place a 16 by 16 m shed at (0,0), height 8 m, and a 10 by 16 m tower at (28,0), height 18 m. Both sit at grade. Join them with a bridge at (16,6), 12 m along x and 4 m along y, from elevation 4 to 6 m. Use IDs shed, tower, and bridge.",
    source: design(shed, tower, bridge),
    revision: "Widen the bridge to 6 m along y while retaining its centerline and elevation. Keep its x endpoints fixed and leave the shed and tower exactly as they are.",
    target: design(shed, tower, { ...bridge, y: 5, depth: 6 }),
  },
  {
    id: "raised-school-canopy",
    precedent: { project: "Gando Primary School", url: "https://www.archdaily.com/785955/primary-school-in-gando-kere-architecture" },
    brief: "Make a ground-level classroom block at (0,0), 20 by 8 m and 3 m high, named classrooms. Add a separate canopy 0.4 m thick at elevation 4 m that projects 2 m past every edge. Name it canopy.",
    source: design(classrooms, canopy),
    revision: "Raise the canopy so there is 2 m of clear vertical space above the classrooms. Keep the overhang, canopy thickness, and classroom block unchanged.",
    target: design(classrooms, { ...canopy, base: 5 }),
  },
];

export function studyExamples() {
  const schema = JSON.stringify(z.toJSONSchema(designSchema));
  return studies.flatMap((study) => [
    { id: study.id + "-create", prompt: study.brief, answer: study.source },
    { id: study.id + "-revise", prompt: study.revision + "\nSource design:\n" + JSON.stringify(study.source), answer: study.target },
  ].map(({ id, prompt, answer }) => ({
    id,
    projectId: study.id,
    split: "train",
    provenance: { kind: "original-study", precedent: study.precedent },
    messages: [
      { role: "user", content: designInstruction + "\n" + prompt + "\nJSON Schema:\n" + schema },
      { role: "assistant", content: JSON.stringify(answer) },
    ],
  })));
}

if (import.meta.main) {
  for (const example of studyExamples()) console.log(JSON.stringify(example));
}
