import {
    Camera,
    CameraMode,
    capsule,
    DirectionalLight,
    GlobalAmbientLight,
    lookAtRotation,
    Materials,
    Meshes,
    type MeshHandle,
    MeshInstance,
    MeshMaterial,
    MeshPlugin,
    type Plugin,
    PointLight,
    StandardMaterial,
    StandardRenderer,
    Transform,
    type World,
} from "@dylanebert/shallot";
import { CameraViewport, RenderLayers } from "@dylanebert/shallot/rendering";
import type { MaterialHandle } from "@dylanebert/shallot/standard/rendering";
import {
    antModel,
    berkeleyFootHalfExtents,
    berkeleyModel,
    conjugate,
    go1Model,
    humanoidModel,
    op3Model,
    rotate,
} from "@dylanebert/shallot-gpu-physics/rows";
import {
    isAntRecord,
    isBerkeleyRecord,
    isGo1Record,
    isOp3Record,
    type RecordedWorld,
    type RecordHeader,
} from "./record";

function segmentRotation(x: number, y: number, z: number): [number, number, number, number] {
    const norm = Math.hypot(z, -x, 1 + y);
    return norm > 1e-8 ? [z / norm, 0, -x / norm, (1 + y) / norm] : [1, 0, 0, 0];
}

// Flat side and cap normals keep the OP3 actuators visibly faceted.
function jointCylinder(radius = 0.019, halfLength = 0.017) {
    const vertices: number[] = [],
        indices: number[] = [];
    const vertex = (x: number, y: number, z: number, nx: number, ny: number, nz: number) => {
        const i = vertices.length / 8;
        vertices.push(x, y, z, 0, nx, ny, nz, 0);
        return i;
    };
    for (let i = 0; i < 8; i++) {
        const a = (i * Math.PI) / 4,
            b = ((i + 1) * Math.PI) / 4;
        const x = radius * Math.cos(a),
            z = radius * Math.sin(a);
        const X = radius * Math.cos(b),
            Z = radius * Math.sin(b);
        const nx = Math.cos((a + b) / 2),
            nz = Math.sin((a + b) / 2);
        const k = vertex(x, -halfLength, z, nx, 0, nz);
        vertex(x, halfLength, z, nx, 0, nz);
        vertex(X, halfLength, Z, nx, 0, nz);
        vertex(X, -halfLength, Z, nx, 0, nz);
        indices.push(k, k + 1, k + 2, k, k + 2, k + 3);
        for (const side of [-1, 1]) {
            const y = side * halfLength;
            const j = vertex(0, y, 0, 0, side, 0);
            vertex(x, y, z, 0, side, 0);
            vertex(X, y, Z, 0, side, 0);
            indices.push(j, j + (side > 0 ? 2 : 1), j + (side > 0 ? 1 : 2));
        }
    }
    return { vertices: Float32Array.from(vertices), indices: Uint32Array.from(indices) };
}

/** Pose-only scene. No physics plugin or bodies are installed. */
export class ReplayScene {
    readonly entities: number[][] = [];
    readonly geometry: {
        entity: number;
        body: number;
        world: number;
        position: number[];
        rotation: number[];
    }[] = [];
    camera = -1;
    readonly cameras: number[] = [];
    readonly lights: number[] = [];
    private readonly model = humanoidModel();
    private readonly sideOffset: number[];
    private readonly arrows: number[][] = [];
    private readonly grids: { lines: [number, number][]; x: number; z: number }[] = [];
    static forRecord(header: RecordHeader): ReplayScene {
        return new ReplayScene(
            header.worlds,
            header.shape?.[0] === 67,
            isGo1Record(header),
            isOp3Record(header),
            isAntRecord(header),
            isBerkeleyRecord(header),
            header.scale,
        );
    }
    readonly tiles: { x: number; y: number; width: number; height: number; span: number }[] = [];
    resize(
        world: World,
        width: number,
        height: number,
        region = { x: 0, y: 0, width, height },
    ): void {
        const columns = this.worlds === 1 ? 1 : Math.ceil(Math.sqrt(this.worlds));
        const rows = Math.ceil(this.worlds / columns);
        this.tiles.length = 0;
        for (let w = 0; w < this.worlds; w++) {
            const x = Math.floor(((w % columns) * region.width) / columns);
            const y = Math.floor((Math.floor(w / columns) * region.height) / rows);
            const tileWidth = Math.floor((((w % columns) + 1) * region.width) / columns) - x;
            const tileHeight =
                Math.floor(((Math.floor(w / columns) + 1) * region.height) / rows) - y;
            // ±1.8 travel plus cart and horizontal pole, with margin on both sides.
            const span = this.ant
                ? this.scale * Math.max(2.8, (1.95 * tileWidth) / tileHeight)
                : this.berkeley
                  ? Math.max(1.5, (1.15 * tileWidth) / tileHeight)
                  : this.op3
                    ? this.scale * Math.max(0.9, (0.68 * tileWidth) / tileHeight)
                    : this.go1
                      ? Math.max(2.1, (1.25 * tileWidth) / tileHeight)
                      : this.humanoid
                        ? 5.5
                        : 6.09 * 1.16;
            const camera = this.cameras[w];
            world.storage(Camera).size.set(camera, span / 2 / (tileWidth / tileHeight));
            const viewport = world.storage(CameraViewport);
            viewport.x.set(camera, x);
            viewport.y.set(camera, y);
            viewport.width.set(camera, tileWidth);
            viewport.height.set(camera, tileHeight);
            this.tiles.push({
                x: viewport.x.get(camera),
                y: viewport.y.get(camera),
                width: viewport.width.get(camera),
                height: viewport.height.get(camera),
                span: (world.storage(Camera).size.get(camera) * 2 * tileWidth) / tileHeight,
            });
        }
    }
    readonly plugin: Plugin;
    constructor(
        readonly worlds: number,
        readonly humanoid = false,
        readonly go1 = false,
        readonly op3 = false,
        readonly ant = false,
        readonly berkeley = false,
        readonly scale = 1,
    ) {
        // MuJoCo trackcom keeps the camera's qpos0 world-space offset from subtree COM.
        const bodies = this.model.bodies.slice(1);
        const mass = bodies.reduce((sum, b) => sum + b.mass, 0);
        const positions = bodies.map((body) => {
            const [x, y, z, w] = body.rotation,
                [a, b, c] = body.center;
            const rotated = [
                (1 - 2 * (y * y + z * z)) * a + 2 * (x * y - z * w) * b + 2 * (x * z + y * w) * c,
                2 * (x * y + z * w) * a + (1 - 2 * (x * x + z * z)) * b + 2 * (y * z - x * w) * c,
                2 * (x * z - y * w) * a + 2 * (y * z + x * w) * b + (1 - 2 * (x * x + y * y)) * c,
            ];
            return body.position.map((v, i) => v + rotated[i]);
        });
        const com = [0, 1, 2].map(
            (axis) => bodies.reduce((sum, b, i) => sum + b.mass * positions[i][axis], 0) / mass,
        );
        this.sideOffset = bodies[0].position.map((v, i) => v + [0, 1, 3][i] - com[i]);
        this.plugin = {
            name: "TaskReplay",
            dependencies: [MeshPlugin],
            initialize: (world) => this.initialize(world),
        };
    }
    get joystick(): boolean {
        return this.go1 || this.op3 || this.berkeley;
    }
    private get walker(): boolean {
        return this.joystick || this.ant;
    }
    private initialize(world: World): void {
        const ambient = world.resource(GlobalAmbientLight);
        ambient.color = 0xd8e4ff;
        ambient.brightness = this.walker ? 150 : this.humanoid ? 80 : 380;
        const sun = world.create();
        world.add(sun, Transform, {
            rotation: this.op3
                ? lookAtRotation(0, 0, 0, -0.6, -1, -0.5)
                : lookAtRotation(0, 0, 0, 1, -2, -0.35),
        });
        world.add(sun, DirectionalLight, {
            color: 0xffe8cc,
            illuminance: this.walker ? 800 : this.humanoid ? 200 : 6000,
        });
        if (this.humanoid || this.walker) world.add(sun, RenderLayers, { mask: 0xffffffff });
        // Clear and present the background once over the whole view. Tile cameras
        // composite their geometry over it, including the first tile.
        const background = world.create();
        world.add(background, Camera, { clearColor: 0x191816, order: -1 });
        world.add(background, StandardRenderer);
        world.add(background, Transform, { translation: [0, 10000, 10] });
        for (let w = 0; w < this.worlds; w++) {
            const camera = world.create();
            this.cameras.push(camera);
            if (w === 0) this.camera = camera;
            world.add(camera, Camera, {
                mode: this.humanoid ? CameraMode.Perspective : CameraMode.Orthographic,
                ...(this.humanoid ? { fov: 45, far: 12 } : {}),
                order: w,
            });
            world.add(camera, CameraViewport, { x: 0, y: 0, width: 1, height: 1 });
            world.add(camera, StandardRenderer);
            if (this.humanoid || this.walker)
                world.add(camera, RenderLayers, { mask: this.layer(w) });
            world.add(camera, Transform, {
                translation: this.humanoid ? [this.offset(w), 2.5, 3] : [this.offset(w), 1.3, 10],
                // humanoid.xml side: z-up pos=(0,-3,1), xyaxes=(1,0,0,0,1,2).
                rotation: this.ant
                    ? lookAtRotation(1.5, 2, 1.8, 0, 0.55, 0)
                    : this.berkeley
                      ? lookAtRotation(1, 1.05, 1.25, 0, 0.4, 0)
                      : this.op3
                        ? lookAtRotation(0.7, 0.46, 0.8, 0, 0, 0)
                        : this.go1
                          ? lookAtRotation(0, 0.96, 1.55, 0, 0, 0)
                          : this.humanoid
                            ? lookAtRotation(0, 1, 3, 0, 0, 1)
                            : lookAtRotation(0, 1.3, 10, 0, 1.3, 0),
            });
        }
        const materials = world.resource(Materials);
        const cart = materials.add(
            StandardMaterial({ baseColor: [0.72, 0.4, 0.05, 1], perceptualRoughness: 0.38 }),
        );
        const pole = materials.add(
            StandardMaterial({ baseColor: [0.86, 0.83, 0.75, 1], perceptualRoughness: 0.5 }),
        );
        const rail = materials.add(
            StandardMaterial({
                baseColor: this.walker ? [0.062, 0.054, 0.046, 1] : [0.085, 0.08, 0.072, 1],
                perceptualRoughness: 0.82,
            }),
        );
        if (this.walker) {
            const body = this.ant
                ? materials.add(
                      StandardMaterial({
                          baseColor: [0.53, 0.19, 0.1, 1],
                          perceptualRoughness: 0.58,
                      }),
                  )
                : this.berkeley
                  ? materials.add(
                        StandardMaterial({
                            baseColor: [0.19, 0.47, 0.31, 1],
                            perceptualRoughness: 0.58,
                        }),
                    )
                  : this.op3
                    ? materials.add(
                          StandardMaterial({
                              baseColor: [0.16, 0.42, 0.56, 1],
                              perceptualRoughness: 0.58,
                          }),
                      )
                    : cart;
            const joints =
                this.op3 || this.ant || this.berkeley
                    ? materials.add(
                          StandardMaterial({
                              baseColor: [0.065, 0.071, 0.081, 1],
                              perceptualRoughness: 0.72,
                          }),
                      )
                    : pole;
            this.initializeWalker(world, body, joints, rail);
            return;
        }
        if (this.humanoid) {
            const model = this.model;
            const grid = materials.add(
                StandardMaterial({ baseColor: [0.16, 0.15, 0.13, 1], perceptualRoughness: 1 }),
            );
            for (let w = 0; w < this.worlds; w++) {
                const entities = model.bodies.map(() => {
                    const e = world.create();
                    world.add(e, Transform);
                    return e;
                });
                const light = world.create();
                this.lights.push(light);
                world.add(light, Transform, { translation: [this.offset(w) - 2, 5, 2] });
                world.add(light, PointLight, {
                    intensity: 350000,
                    range: 12,
                    shadowMapsEnabled: 1,
                    depthBias: 0.005,
                    shadowNormalBias: 0.3,
                });
                world.add(light, RenderLayers, { mask: this.layer(w) });
                const halfExtent = model.shapes[0].b[0];
                for (let line = -halfExtent; line <= halfExtent; line++) {
                    for (const alongX of [true, false]) {
                        const e = world.create();
                        world.add(e, Transform, {
                            translation: [
                                this.offset(w) + (alongX ? 0 : line),
                                0.002,
                                alongX ? line : 0,
                            ],
                            scale: alongX
                                ? [2 * halfExtent, 0.003, 0.012]
                                : [0.012, 0.003, 2 * halfExtent],
                        });
                        world.add(e, MeshInstance);
                        world.add(e, MeshMaterial, grid);
                        world.add(e, RenderLayers, { mask: this.layer(w) });
                    }
                }
                for (const shape of model.shapes) {
                    const e = world.create();
                    world.add(e, Transform);
                    world.add(e, RenderLayers, { mask: this.layer(w) });

                    if (shape.body === 0) {
                        world.add(e, MeshInstance);
                        world.add(e, MeshMaterial, rail);
                        world
                            .storage(Transform)
                            .scale.set(
                                e,
                                ...(shape.b.map((v) => 2 * v) as [number, number, number]),
                            );
                    } else {
                        const delta = shape.b.map((v, i) => v - shape.a[i]);
                        const length = Math.hypot(...delta);
                        const mesh = world.resource(Meshes).add({
                            name: "humanoid",
                            ...capsule(shape.radius, Math.max(length, 0.0001)),
                        });
                        world.add(e, MeshInstance, { mesh });
                        world.add(e, MeshMaterial, shape.body <= 3 ? cart : pole);
                        const center = model.bodies[shape.body].center;
                        world
                            .storage(Transform)
                            .translation.set(
                                e,
                                ...(shape.a.map((v, i) => (v + shape.b[i]) / 2 - center[i]) as [
                                    number,
                                    number,
                                    number,
                                ]),
                            );
                        if (length > 0) {
                            const [x, y, z] = delta.map((v) => v / length);
                            world.storage(Transform).rotation.set(e, ...segmentRotation(x, y, z));
                        }
                    }
                    const t = world.storage(Transform);
                    this.geometry.push({
                        entity: e,
                        body: shape.body,
                        world: w,
                        position: [
                            t.translation.x.get(e),
                            t.translation.y.get(e),
                            t.translation.z.get(e),
                        ],
                        rotation: [
                            t.rotation.x.get(e),
                            t.rotation.y.get(e),
                            t.rotation.z.get(e),
                            t.rotation.w.get(e),
                        ],
                    });
                }
                this.entities.push(entities);
            }
            return;
        }
        const poleMesh = world.resource(Meshes).add({ name: "pole", ...capsule(0.045, 1) });
        const railMesh = world.resource(Meshes).add({ name: "rail", ...capsule(0.02, 4) });
        for (let w = 0; w < this.worlds; w++) {
            for (const z of [-0.07, 0.07]) {
                const entity = world.create();
                world.add(entity, MeshInstance, { mesh: railMesh });
                world.add(entity, MeshMaterial, rail);
                world.add(entity, Transform, {
                    translation: [this.offset(w), 1, z],
                    rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2],
                });
            }
            const entities: number[] = [];
            for (let b = 0; b < 3; b++) {
                const entity = world.create();
                entities.push(entity);
                if (b !== 0) {
                    world.add(entity, MeshInstance, b === 2 ? { mesh: poleMesh } : {});
                    world.add(entity, MeshMaterial, b === 1 ? cart : pole);
                }
                world.add(entity, Transform, {
                    scale: b === 1 ? [0.4, 0.2, 0.3] : [1, 1, 1],
                });
            }
            this.entities.push(entities);
        }
    }
    private initializeWalker(
        world: World,
        trunk: MaterialHandle,
        leg: MaterialHandle,
        ground: MaterialHandle,
    ): void {
        const berkeley = this.berkeley ? berkeleyModel() : undefined;
        const scale = this.scale;
        const op3 = this.op3 ? op3Model(scale) : undefined;
        const ant = this.ant ? antModel(scale) : undefined;
        const model = go1Model();
        const meshes = world.resource(Meshes);
        const materials = world.resource(Materials);
        const grid = materials.add(StandardMaterial({ baseColor: [0.12, 0.105, 0.09, 1] }));
        const command = materials.add(
            StandardMaterial({ baseColor: [0.66, 0.31, 0.1, 1], emissive: [0.22, 0.09, 0.02] }),
        );
        const legs = (op3 || ant || berkeley ? [] : model.slice(1)).map((body, i) => {
            const end = model[i + 2]?.parent === i + 1 ? model[i + 2].offset : [0, 0, -0.213];
            const length = Math.hypot(...end);
            const radius = i % 3 === 0 ? 0.038 : i % 3 === 1 ? 0.024 : 0.017;
            return {
                mesh: meshes.add({ name: body.name, ...capsule(radius, length) }),
                rotation: segmentRotation(end[0] / length, end[1] / length, end[2] / length),
                position: end.map((x, axis) => x / 2 - body.center[axis]),
            };
        });
        const op3Joint =
            op3 &&
            meshes.add({ name: "OP3 joint", ...jointCylinder(0.019 * scale, 0.017 * scale) });
        const op3Segments = op3?.flatMap((body, i) => {
            if (!/(sho_roll|el_link|hip_pitch|knee_link)/.test(body.name)) return [];
            const end = op3.find((b) => b.parent === i)?.offset ?? [
                0,
                (body.name.startsWith("l_") ? 0.079 : -0.079) * scale,
                0,
            ];
            const length = Math.hypot(...end);
            const radius = (/hip|knee/.test(body.name) ? 0.022 : 0.018) * scale;
            return [
                {
                    body: i + 1,
                    mesh: meshes.add({
                        name: body.name,
                        ...capsule(radius, Math.max(0, length - radius * 1.6), 8, 4),
                    }),
                    rotation: segmentRotation(end[0] / length, end[1] / length, end[2] / length),
                    position: end.map((x) => x / 2),
                },
            ];
        });
        const berkeleyJoint =
            berkeley && meshes.add({ name: "Berkeley hinge", ...jointCylinder(0.033, 0.034) });
        const berkeleyFoot =
            berkeley &&
            meshes.add({ name: "Berkeley foot cylinder", ...jointCylinder(0.027, 0.0325) });
        const berkeleyLinks = berkeley?.flatMap((body, i) => {
            if (i === 0) return [];
            const end = berkeley.find((b) => b.parent === i)?.offset;
            if (!end) return [];
            const length = Math.hypot(...end);
            const radius = length > 0.1 ? 0.028 : 0.021;
            return [
                {
                    body: i + 1,
                    mesh: meshes.add({
                        name: body.name,
                        ...capsule(radius, Math.max(0, length - radius), 8, 4),
                    }),
                    rotation: segmentRotation(end[0] / length, end[1] / length, end[2] / length),
                    position: end.map((x) => x / 2),
                },
            ];
        });
        const antJoint =
            ant && meshes.add({ name: "Ant hinge", ...jointCylinder(0.09 * scale, 0.075 * scale) });
        const antFoot =
            ant && meshes.add({ name: "Ant foot", ...capsule(ant.radius, 0.03 * scale, 8, 4) });
        const antLinks = ant?.bodies.slice(1).map((body) => {
            const length = Math.hypot(...body.center);
            return {
                mesh: meshes.add({
                    name: "Ant link",
                    ...capsule(ant.radius * 0.83, 2 * length, 8, 4),
                }),
                rotation: segmentRotation(
                    body.center[0] / length,
                    body.center[1] / length,
                    body.center[2] / length,
                ),
            };
        });
        for (let w = 0; w < this.worlds; w++) {
            const meshEntity = (material: MaterialHandle, mesh?: MeshHandle) => {
                const e = world.create();
                world.add(e, Transform);
                world.add(e, MeshInstance, mesh === undefined ? {} : { mesh });
                world.add(e, MeshMaterial, material);
                world.add(e, RenderLayers, { mask: this.layer(w) });
                return e;
            };
            this.entities.push(
                Array.from({ length: (ant?.bodies ?? berkeley ?? op3 ?? model).length + 1 }, () => {
                    const e = world.create();
                    world.add(e, Transform);
                    return e;
                }),
            );
            const t = world.storage(Transform);
            const floor = meshEntity(ground);
            t.translation.set(floor, this.offset(w), -0.025, 0);
            t.scale.set(floor, 100, 0.05, 100);
            const lines: [number, number][] = [];
            for (let i = 0; i <= 16; i++) {
                const x = meshEntity(grid),
                    z = meshEntity(grid);
                t.scale.set(x, 0.004, 0.002, 4);
                t.scale.set(z, 4, 0.002, 0.004);
                lines.push([x, z]);
            }
            this.grids.push({ lines, x: Number.NaN, z: Number.NaN });
            const light = world.create();
            this.lights.push(light);
            world.add(light, Transform);
            world.add(light, PointLight, {
                intensity: this.op3 || this.ant || this.berkeley ? 1600 : 10000,
                range: 4,
                shadowMapsEnabled: 1,
                depthBias: 0.005,
                shadowNormalBias: 0.1,
            });
            world.add(light, RenderLayers, { mask: this.layer(w) });
            if (ant && antLinks) {
                const identity = [0, 0, 0, 1];
                const attach = (
                    body: number,
                    material: MaterialHandle,
                    position: number[],
                    rotation: number[],
                    mesh?: MeshHandle,
                ) => {
                    const entity = meshEntity(material, mesh);
                    this.geometry.push({ entity, body, world: w, position, rotation });
                    return entity;
                };
                const shell = attach(1, trunk, [0, 0, 0], identity);
                t.scale.set(shell, 0.46 * scale, 0.46 * scale, 0.26 * scale);
                for (const [i, joint] of ant.joints.entries()) {
                    const body = ant.bodies[joint.b - 1];
                    const { mesh, rotation } = antLinks[i];
                    if (joint.a === 1)
                        attach(
                            1,
                            trunk,
                            joint.anchorA.map((x) => x / 2),
                            rotation,
                            mesh,
                        );
                    attach(joint.b, trunk, [0, 0, 0], rotation, mesh);
                    attach(
                        joint.b,
                        leg,
                        body.center.map((x) => -x),
                        segmentRotation(...joint.axis),
                        antJoint,
                    );
                    if (body.foot)
                        attach(
                            joint.b,
                            leg,
                            body.foot.map((x, k) => x - body.center[k]),
                            rotation,
                            antFoot,
                        );
                }
                continue;
            }
            this.arrows.push([meshEntity(command), meshEntity(command), meshEntity(command)]);
            if (berkeley) {
                const attach = (
                    body: number,
                    material: MaterialHandle,
                    position: number[],
                    rotation: number[],
                    mesh?: MeshHandle,
                    size?: number[],
                ) => {
                    const entity = meshEntity(material, mesh);
                    if (size) t.scale.set(entity, size[0], size[1], size[2]);
                    this.geometry.push({
                        entity,
                        body,
                        world: w,
                        position: position.map((x, axis) => x - berkeley[body - 1].center[axis]),
                        rotation,
                    });
                };
                const identity = [0, 0, 0, 1];
                attach(1, trunk, [0.01, 0, 0.11], identity, undefined, [0.21, 0.22, 0.29]);
                for (const [i, body] of berkeley.entries()) {
                    if (body.hinge)
                        attach(
                            i + 1,
                            leg,
                            body.anchor,
                            segmentRotation(...rotate(conjugate(body.localFrame), [0, 0, 1])),
                            berkeleyJoint,
                        );
                    if (body.foot) {
                        attach(
                            i + 1,
                            leg,
                            [0, 0, 0],
                            identity,
                            undefined,
                            berkeleyFootHalfExtents.map((x) => 2 * x),
                        );
                        attach(
                            i + 1,
                            leg,
                            rotate(conjugate(body.localFrame), [0, 0.0430961687, 0.0255]),
                            segmentRotation(...rotate(conjugate(body.localFrame), [0, 0, 1])),
                            berkeleyFoot,
                        );
                    }
                }
                for (const link of berkeleyLinks!)
                    attach(link.body, trunk, link.position, link.rotation, link.mesh);
                continue;
            }
            if (op3) {
                const attach = (
                    body: number,
                    material: MaterialHandle,
                    position: number[],
                    rotation: number[],
                    mesh?: MeshHandle,
                    size?: number[],
                ) => {
                    const e = meshEntity(material, mesh);
                    if (size) t.scale.set(e, size[0], size[1], size[2]);
                    this.geometry.push({
                        entity: e,
                        body,
                        world: w,
                        position: position.map((x, k) => x - op3[body - 1].center[k]),
                        rotation,
                    });
                };
                const identity = [0, 0, 0, 1];
                const scaled = (v: number[]) => v.map((x) => x * scale);
                attach(
                    1,
                    trunk,
                    scaled([-0.011, 0, 0.064]),
                    identity,
                    undefined,
                    scaled([0.081, 0.109, 0.136]),
                );
                attach(
                    3,
                    trunk,
                    scaled([0.002, -0.018, 0.029]),
                    identity,
                    undefined,
                    scaled([0.071, 0.086, 0.067]),
                );
                op3.forEach((body, i) => {
                    if (body.axis)
                        attach(
                            i + 1,
                            leg,
                            [0, 0, 0],
                            segmentRotation(body.axis[0], body.axis[1], body.axis[2]),
                            op3Joint,
                        );
                    for (const foot of body.feet)
                        attach(
                            i + 1,
                            leg,
                            foot.center,
                            identity,
                            undefined,
                            foot.halfExtents.map((x) => 2 * x),
                        );
                });
                for (const segment of op3Segments!)
                    attach(segment.body, trunk, segment.position, segment.rotation, segment.mesh);
                continue;
            }
            const shell = meshEntity(trunk);
            t.scale.set(shell, 0.38, 0.13, 0.11);
            this.geometry.push({
                entity: shell,
                body: 1,
                world: w,
                position: model[0].center.map((x) => -x),
                rotation: [0, 0, 0, 1],
            });
            const nose = meshEntity(leg);
            t.scale.set(nose, 0.08, 0.084, 0.076);
            this.geometry.push({
                entity: nose,
                body: 1,
                world: w,
                position: [0.214 - model[0].center[0], -model[0].center[1], -model[0].center[2]],
                rotation: [0, 0, 0, 1],
            });
            for (const [i, segment] of legs.entries()) {
                const e = meshEntity(leg, segment.mesh);
                this.geometry.push({
                    entity: e,
                    body: i + 2,
                    world: w,
                    position: segment.position,
                    rotation: segment.rotation,
                });
            }
        }
    }
    private layer(w: number): number {
        // RenderLayers is a 32-bit mask; distant tiles reuse bits above 32 worlds.
        return (1 << (w % 32)) >>> 0;
    }
    offset(w: number): number {
        return (w - (this.worlds - 1) / 2) * 20;
    }
    pose(world: World, frame: RecordedWorld[]): void {
        if (frame.length !== this.worlds) throw new Error("Record world count changed");
        const transforms = world.storage(Transform);
        for (const g of this.geometry) {
            const pose = frame[g.world].poses[g.body];
            const [x, y, z, w] = pose.rotation,
                [a, b, c, d] = g.rotation;
            const [vx, vy, vz] = g.position;
            const tx = 2 * (y * vz - z * vy),
                ty = 2 * (z * vx - x * vz),
                tz = 2 * (x * vy - y * vx);
            transforms.translation.set(
                g.entity,
                pose.position[0] + this.offset(g.world) + vx + w * tx + y * tz - z * ty,
                pose.position[1] + vy + w * ty + z * tx - x * tz,
                pose.position[2] + vz + w * tz + x * ty - y * tx,
            );
            transforms.rotation.set(
                g.entity,
                w * a + x * d + y * c - z * b,
                w * b + y * d + z * a - x * c,
                w * c + z * d + x * b - y * a,
                w * d - x * a - y * b - z * c,
            );
        }
        for (let w = 0; w < frame.length; w++) {
            if (this.humanoid) {
                const com = [0, 0, 0];
                let mass = 0;
                for (let b = 1; b < this.model.bodies.length; b++) {
                    const m = this.model.bodies[b].mass;
                    mass += m;
                    for (let axis = 0; axis < 3; axis++)
                        com[axis] += m * frame[w].poses[b].position[axis];
                }
                for (let axis = 0; axis < 3; axis++) com[axis] /= mass;
                transforms.translation.set(
                    this.cameras[w],
                    this.offset(w) + com[0] + this.sideOffset[0],
                    com[1] + this.sideOffset[1],
                    com[2] + this.sideOffset[2],
                );
                transforms.translation.set(
                    this.lights[w],
                    this.offset(w) + com[0] - 2,
                    5,
                    com[2] + 2,
                );
            }
            if (this.walker) {
                const [x, , z] = frame[w].poses[1].position;
                const origin = this.offset(w);
                transforms.translation.set(
                    this.cameras[w],
                    origin +
                        x +
                        (this.ant
                            ? 1.5 * this.scale
                            : this.berkeley
                              ? 1
                              : this.op3
                                ? 0.7 * this.scale
                                : 0),
                    this.ant
                        ? 2 * this.scale
                        : this.berkeley
                          ? 1.05
                          : this.op3
                            ? 0.69 * this.scale
                            : 1.12,
                    z +
                        (this.ant
                            ? 1.8 * this.scale
                            : this.berkeley
                              ? 1.25
                              : this.op3
                                ? 0.8 * this.scale
                                : 1.55),
                );
                transforms.translation.set(
                    this.lights[w],
                    origin + x - 0.75,
                    this.op3 ? 0.95 * this.scale : 1.6,
                    z + 0.8,
                );
                // Keep world-aligned floor marks in view even on a long rollout.
                const grid = this.grids[w];
                const gx = Math.round(4 * x) / 4,
                    gz = Math.round(4 * z) / 4;
                if (grid.x !== gx || grid.z !== gz) {
                    grid.x = gx;
                    grid.z = gz;
                    grid.lines.forEach(([lineX, lineZ], i) => {
                        const d = (i - 8) / 4;
                        transforms.translation.set(lineX, origin + gx + d, 0.001, gz);
                        transforms.translation.set(lineZ, origin + gx, 0.001, gz + d);
                    });
                }
            }
            if (this.joystick) {
                const {
                    position: [x, y, z],
                    rotation: [qx, qy, qz, qw],
                } = frame[w].poses[1];
                const origin = this.offset(w);
                const [forward, left] = frame[w].command ?? [0, 0];
                // Project the trunk's +X forward onto the floor. Positive local Y is left.
                const heading = Math.atan2(2 * (qx * qz - qy * qw), 1 - 2 * (qy * qy + qz * qz));
                const angle = heading - Math.atan2(left, forward);
                const length = 0.25 * Math.hypot(forward, left);
                const ax = origin + x,
                    ay = y + (this.op3 ? 0.24 * this.scale : 0.2),
                    az = z;
                const bar = (
                    entity: number,
                    px: number,
                    pz: number,
                    along: number,
                    size: number,
                ) => {
                    transforms.translation.set(entity, px, ay, pz);
                    transforms.rotation.set(
                        entity,
                        0,
                        -Math.sin(along / 2),
                        0,
                        Math.cos(along / 2),
                    );
                    transforms.scale.set(entity, size, 0.01, length > 0 ? 0.014 : 0);
                };
                const [shaft, a, b] = this.arrows[w];
                const tipX = ax + length * Math.cos(angle),
                    tipZ = az + length * Math.sin(angle);
                bar(shaft, (ax + tipX) / 2, (az + tipZ) / 2, angle, length);
                const head = Math.min(0.075, length / 2);
                for (const [entity, side] of [
                    [a, -1],
                    [b, 1],
                ] as const) {
                    const arm = angle + side * 0.65;
                    bar(
                        entity,
                        tipX - (head * Math.cos(arm)) / 2,
                        tipZ - (head * Math.sin(arm)) / 2,
                        arm,
                        head,
                    );
                }
            }
            for (let b = 0; b < this.entities[w].length; b++) {
                const pose = frame[w].poses[b];
                const entity = this.entities[w][b];
                transforms.translation.set(
                    entity,
                    pose.position[0] + this.offset(w),
                    pose.position[1],
                    pose.position[2],
                );
                transforms.rotation.set(
                    entity,
                    pose.rotation[0],
                    pose.rotation[1],
                    pose.rotation[2],
                    pose.rotation[3],
                );
            }
        }
    }
}
