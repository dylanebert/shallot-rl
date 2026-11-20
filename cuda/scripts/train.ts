import { trainCommand } from "@dylanebert/shallot-rl/train";
import { createTrainingBackend } from "../src/training-backend";

await trainCommand(process.argv.slice(2), createTrainingBackend);
