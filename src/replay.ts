import {
    Camera,
    CameraMode,
    capsule,
    DirectionalLight,
    GlobalAmbientLight,
    lookAtRotation,
    Materials,
    Meshes,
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
import { humanoidModel } from "@dylanebert/shallot-gpu-physics";
import type { RecordedWorld } from "./record";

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
            const span = this.humanoid ? 5.5 : 6.09 * 1.16;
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
    private initialize(world: World): void {
        const ambient = world.resource(GlobalAmbientLight);
        ambient.color = 0xd8e4ff;
        ambient.brightness = this.humanoid ? 80 : 380;
        const sun = world.create();
        world.add(sun, Transform, { rotation: lookAtRotation(0, 0, 0, 1, -2, -0.35) });
        world.add(sun, DirectionalLight, {
            color: 0xffe8cc,
            illuminance: this.humanoid ? 200 : 6000,
        });
        if (this.humanoid) world.add(sun, RenderLayers, { mask: 0xffffffff });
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
            if (this.humanoid) world.add(camera, RenderLayers, { mask: this.layer(w) });
            world.add(camera, Transform, {
                translation: this.humanoid ? [this.offset(w), 2.5, 3] : [this.offset(w), 1.3, 10],
                // humanoid.xml side: z-up pos=(0,-3,1), xyaxes=(1,0,0,0,1,2).
                rotation: this.humanoid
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
            StandardMaterial({ baseColor: [0.085, 0.08, 0.072, 1], perceptualRoughness: 0.82 }),
        );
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
                            const norm = Math.hypot(z, 0, -x, 1 + y);
                            world
                                .storage(Transform)
                                .rotation.set(
                                    e,
                                    ...((norm > 1e-8
                                        ? [z / norm, 0, -x / norm, (1 + y) / norm]
                                        : [1, 0, 0, 0]) as [number, number, number, number]),
                                );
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
