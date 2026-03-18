/**
 * Structured logger for the MiroFish gateway.
 *
 * Wraps pino so application code never calls console.log directly.
 * In test environments (NODE_ENV=test) the logger is silenced.
 */
import pino from "pino";

const isDev =
  process.env["NODE_ENV"] !== "production" && process.env["NODE_ENV"] !== "test";

const isTest = process.env["NODE_ENV"] === "test";

export const logger = pino({
  level: isTest ? "silent" : isDev ? "debug" : "info",
  ...(isDev && {
    transport: {
      target: "pino-pretty",
      options: { colorize: true },
    },
  }),
});
