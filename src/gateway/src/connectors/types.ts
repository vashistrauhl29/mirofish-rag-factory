/**
 * Core interfaces for the enterprise connector layer.
 *
 * Each connector is an independent mock data source that returns
 * deterministic ConnectorRecord objects.  No external network calls
 * or Python subprocess invocations are made — this is a standalone
 * demonstration product.
 */

export interface ConnectorRecord {
  readonly chunkId: string;
  readonly sourceId: string;
  readonly url: string;
  readonly title: string;
  readonly text: string;
  readonly authors: readonly string[];
  readonly publishedDate: string | null;
  readonly language: string | null;
  readonly embeddingDim: number;
}

export interface FetchOptions {
  readonly limit: number;
}

export interface ConnectorResult {
  readonly records: readonly ConnectorRecord[];
  readonly sourcePrefix: string;
  readonly fetchedAt: string;
}

export interface Connector {
  readonly sourcePrefix: string;
  fetch(options: FetchOptions): Promise<ConnectorResult>;
}
