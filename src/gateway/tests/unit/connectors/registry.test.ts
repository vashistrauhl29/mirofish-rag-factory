import { describe, expect, it } from "vitest";

import {
  ConnectorRegistry,
  createDefaultRegistry,
} from "../../../src/connectors/registry.js";
import { NotFoundError } from "../../../src/errors/AppError.js";
import type {
  Connector,
  ConnectorResult,
  FetchOptions,
} from "../../../src/connectors/types.js";

const makeStub = (prefix: string): Connector => ({
  sourcePrefix: prefix,
  fetch(_opts: FetchOptions): Promise<ConnectorResult> {
    return Promise.resolve({
      records: [],
      sourcePrefix: prefix,
      fetchedAt: new Date().toISOString(),
    });
  },
});

describe("ConnectorRegistry", () => {
  it("registers and retrieves a connector", () => {
    const registry = new ConnectorRegistry();
    const stub = makeStub("test");
    registry.register(stub);
    expect(registry.get("test")).toBe(stub);
  });

  it("throws NotFoundError for unknown prefix", () => {
    const registry = new ConnectorRegistry();
    expect(() => registry.get("unknown")).toThrow(NotFoundError);
  });

  it("has() returns true for registered prefix", () => {
    const registry = new ConnectorRegistry();
    registry.register(makeStub("x"));
    expect(registry.has("x")).toBe(true);
  });

  it("has() returns false for unregistered prefix", () => {
    const registry = new ConnectorRegistry();
    expect(registry.has("missing")).toBe(false);
  });

  it("prefixes() returns all registered keys", () => {
    const registry = new ConnectorRegistry();
    registry.register(makeStub("a"));
    registry.register(makeStub("b"));
    expect(registry.prefixes()).toEqual(expect.arrayContaining(["a", "b"]));
    expect(registry.prefixes()).toHaveLength(2);
  });

  it("all() returns all connector instances", () => {
    const registry = new ConnectorRegistry();
    const a = makeStub("a");
    const b = makeStub("b");
    registry.register(a);
    registry.register(b);
    expect(registry.all()).toContain(a);
    expect(registry.all()).toContain(b);
  });

  it("overwriting a prefix replaces the connector", () => {
    const registry = new ConnectorRegistry();
    const first = makeStub("dup");
    const second = makeStub("dup");
    registry.register(first);
    registry.register(second);
    expect(registry.get("dup")).toBe(second);
  });
});

describe("createDefaultRegistry", () => {
  it("contains all five source prefixes", () => {
    const registry = createDefaultRegistry();
    const prefixes = registry.prefixes();
    expect(prefixes).toContain("arxiv");
    expect(prefixes).toContain("blog");
    expect(prefixes).toContain("docs");
    expect(prefixes).toContain("news");
    expect(prefixes).toContain("research");
  });

  it("has exactly five connectors", () => {
    const registry = createDefaultRegistry();
    expect(registry.prefixes()).toHaveLength(5);
  });

  it("each connector is fetchable", async () => {
    const registry = createDefaultRegistry();
    for (const connector of registry.all()) {
      const result = await connector.fetch({ limit: 2 });
      expect(result.records.length).toBeGreaterThan(0);
    }
  });
});
