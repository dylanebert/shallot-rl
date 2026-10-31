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
    StandardMaterial,
    StandardRenderer,
    Transform,
    type World,
} from "@dylanebert/shallot";
import type { RecordedWorld } from "./record";

/** Pose-only scene. No physics plugin or bodies are installed. */
export class ReplayScene {
    readonly entities: number[][] = [];
    camera = -1;
    readoutBounds(w: number): { left: number; right: number; top: number; bottom: number } {
        return { left: this.offset(w) - 2.9, right: this.offset(w) + 2.9, top: -0.3, bottom: -1 };
    }
    resize(
        world: World,
        width: number,
        height: number,
        region = { x: 0, y: 0, width, height },
    ): void {
        // Travel, cart half-width, and a flat pole including its capsule cap.
        const halfWidth = ((this.worlds - 1) * 6.6) / 2 + 3.045;
        const size =
            (Math.max(2, halfWidth / (region.width / region.height)) * 1.12 * height) /
            region.height;
        world.storage(Camera).size.set(this.camera, size);
        // Move the subject into the free region without clipping the full-canvas clear.
        const unitsPerPixel = (2 * size) / height;
        world
            .storage(Transform)
            .translation.set(
                this.camera,
                (width / 2 - region.x - region.width / 2) * unitsPerPixel,
                1 + (region.y + region.height / 2 - height / 2) * unitsPerPixel,
                10,
            );
    }
    readonly plugin: Plugin;
    constructor(readonly worlds: number) {
        this.plugin = {
            name: "CartpoleReplay",
            dependencies: [MeshPlugin],
            initialize: (world) => this.initialize(world),
        };
    }
    private initialize(world: World): void {
        const ambient = world.resource(GlobalAmbientLight);
        ambient.color = 0xd8e4ff;
        ambient.brightness = 380;
        const sun = world.create();
        world.add(sun, Transform, { rotation: lookAtRotation(0, 0, 0, 1, -2, -0.35) });
        world.add(sun, DirectionalLight, { color: 0xffe8cc, illuminance: 6000 });
        const camera = world.create();
        this.camera = camera;
        world.add(camera, Camera, { clearColor: 0x191816, mode: CameraMode.Orthographic });
        world.add(camera, StandardRenderer);
        world.add(camera, Transform, {
            translation: [0, 1, 10],
            rotation: lookAtRotation(0, 1, 10, 0, 1, 0),
        });
        this.resize(world, 1, 1);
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
    offset(w: number): number {
        return (w - (this.worlds - 1) / 2) * 6.6;
    }
    pose(world: World, frame: RecordedWorld[]): void {
        if (frame.length !== this.worlds) throw new Error("Record world count changed");
        const transforms = world.storage(Transform);
        for (let w = 0; w < frame.length; w++) {
            for (let b = 0; b < 3; b++) {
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
