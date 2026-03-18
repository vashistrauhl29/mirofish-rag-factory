/**
 * ConnectorRegistry — maps source prefix strings to Connector instances.
 *
 * The registry is populated at startup and consulted by IngestService.
 * Unknown prefixes throw a NotFoundError at lookup time.
 */
import { NotFoundError } from "../errors/AppError.js";
import { ArxivConnector } from "./arxiv.js";
import { BlogConnector } from "./blog.js";
import { DocsConnector } from "./docs.js";
import { NewsConnector } from "./news.js";
import { ResearchConnector } from "./research.js";
import type { Connector } from "./types.js";

export class ConnectorRegistry {
  private readonly connectors = new Map<string, Connector>();

  public register(connector: Connector): void {
    this.connectors.set(connector.sourcePrefix, connector);
  }

  public get(sourcePrefix: string): Connector {
    const connector = this.connectors.get(sourcePrefix);
    if (connector === undefined) {
      throw new NotFoundError(`Connector '${sourcePrefix}'`);
    }
    return connector;
  }

  public has(sourcePrefix: string): boolean {
    return this.connectors.has(sourcePrefix);
  }

  public prefixes(): string[] {
    return Array.from(this.connectors.keys());
  }

  public all(): Connector[] {
    return Array.from(this.connectors.values());
  }
}

/**
 * Build and return a pre-populated registry with all five enterprise connectors.
 */
export function createDefaultRegistry(): ConnectorRegistry {
  const registry = new ConnectorRegistry();
  registry.register(new ArxivConnector());
  registry.register(new BlogConnector());
  registry.register(new DocsConnector());
  registry.register(new NewsConnector());
  registry.register(new ResearchConnector());
  return registry;
}
