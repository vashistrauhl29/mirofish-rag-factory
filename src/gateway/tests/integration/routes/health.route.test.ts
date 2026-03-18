import Fastify from "fastify";
import { describe, expect, it, beforeAll, afterAll } from "vitest";

import { healthRoutes } from "../../../src/routes/health.js";

describe("GET /health", () => {
  const app = Fastify();

  beforeAll(async () => {
    await app.register(healthRoutes);
    await app.ready();
  });

  afterAll(async () => {
    await app.close();
  });

  it("returns 200", async () => {
    const res = await app.inject({ method: "GET", url: "/health" });
    expect(res.statusCode).toBe(200);
  });

  it("returns status ok", async () => {
    const res = await app.inject({ method: "GET", url: "/health" });
    const body: unknown = JSON.parse(res.body);
    expect(body).toMatchObject({ status: "ok" });
  });

  it("returns a version field", async () => {
    const res = await app.inject({ method: "GET", url: "/health" });
    const body: unknown = JSON.parse(res.body);
    expect(body).toHaveProperty("version");
  });

  it("returns a timestamp field", async () => {
    const res = await app.inject({ method: "GET", url: "/health" });
    const body: unknown = JSON.parse(res.body);
    expect(body).toHaveProperty("timestamp");
  });
});
