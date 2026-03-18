/**
 * BlueprintService — loads and exposes the Phase 1 architecture specification.
 *
 * Reads blueprint.json from disk and validates it against the Zod schema.
 * The service is stateless after load; callers may cache the instance.
 */
import { readFile } from "fs/promises";
import { resolve } from "path";

import {
  BlueprintSchema,
  type Blueprint,
  type BlueprintAggregateMetrics,
  type BlueprintArchitectureSpec,
  type BlueprintDataset,
  type BlueprintPipeline,
} from "../schemas/blueprint.schema.js";

export class BlueprintService {
  private blueprint: Blueprint | null = null;

  public async load(blueprintPath: string): Promise<Blueprint> {
    const absPath = resolve(blueprintPath);
    const raw = await readFile(absPath, "utf-8");
    const parsed: unknown = JSON.parse(raw);
    this.blueprint = BlueprintSchema.parse(parsed);
    return this.blueprint;
  }

  private requireLoaded(): Blueprint {
    if (this.blueprint === null) {
      throw new Error("BlueprintService: blueprint not loaded — call load() first");
    }
    return this.blueprint;
  }

  public getBlueprint(): Blueprint {
    return this.requireLoaded();
  }

  public getArchitectureSpec(): BlueprintArchitectureSpec {
    return this.requireLoaded().architecture_spec;
  }

  public getAggregateMetrics(): BlueprintAggregateMetrics {
    return this.requireLoaded().aggregate_metrics;
  }

  public getDataset(): BlueprintDataset {
    return this.requireLoaded().dataset;
  }

  public getPipeline(): BlueprintPipeline {
    return this.requireLoaded().pipeline;
  }

  public isLoaded(): boolean {
    return this.blueprint !== null;
  }
}
