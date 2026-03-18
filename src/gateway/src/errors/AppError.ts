/**
 * Typed error hierarchy for the MiroFish gateway.
 *
 * All errors carry an HTTP status code so route handlers can
 * respond consistently without catching generic Error instances.
 */

export class AppError extends Error {
  public readonly statusCode: number;
  public readonly code: string;

  public constructor(message: string, statusCode: number, code: string) {
    super(message);
    this.name = "AppError";
    this.statusCode = statusCode;
    this.code = code;
  }
}

export class ValidationError extends AppError {
  public constructor(message: string) {
    super(message, 400, "VALIDATION_ERROR");
    this.name = "ValidationError";
  }
}

export class NotFoundError extends AppError {
  public constructor(resource: string) {
    super(`${resource} not found`, 404, "NOT_FOUND");
    this.name = "NotFoundError";
  }
}

export class ConnectorError extends AppError {
  public constructor(connector: string, cause: string) {
    super(`Connector '${connector}' failed: ${cause}`, 502, "CONNECTOR_ERROR");
    this.name = "ConnectorError";
  }
}

export function getErrorMessage(error: unknown): string {
  if (error instanceof Error) {
    return error.message;
  }
  return "Unexpected error";
}
