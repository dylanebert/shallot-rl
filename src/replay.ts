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
import { CameraViewport } from "@dylanebert/shallot/rendering";
import type { RecordedWorld } from "./record";

/** Pose-only scene. No physics plugin or bodies are installed. */
export class ReplayScene {
    readonly entities: number[][] = [];
    camera = -1;
    readonly cameras: number[] = [];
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
            const span = 6.09 * 1.16;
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
                mode: CameraMode.Orthographic,
                order: w,
            });
            world.add(camera, CameraViewport, { x: 0, y: 0, width: 1, height: 1 });
            world.add(camera, StandardRenderer);
            world.add(camera, Transform, {
                translation: [this.offset(w), 1.3, 10],
                rotation: lookAtRotation(0, 1.3, 10, 0, 1.3, 0),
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
        return (w - (this.worlds - 1) / 2) * 20;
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
