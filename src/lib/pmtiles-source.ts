import { addProtocol } from "maplibre-gl";
import { FetchSource, PMTiles, Protocol, type RangeResponse } from "pmtiles";

type SharedRequest = {
  response: Promise<RangeResponse>;
  controller: AbortController;
  callers: number;
};

/**
 * Sends one request when several callers want the same bytes at the same time.
 *
 * MapLibre often asks for one tile twice at once. Chrome's cache can then answer
 * the second range request with status 206 and an empty body, which fails the tile.
 *
 * The network request is cancelled once every caller has aborted, so tiles that
 * leave the view do not hold up the ones in it.
 */
export class SharedRangeSource extends FetchSource {
  private readonly pending = new Map<string, SharedRequest>();

  override async getBytes(
    offset: number,
    length: number,
    signal?: AbortSignal,
    etag?: string,
  ): Promise<RangeResponse> {
    signal?.throwIfAborted();
    const key = `${offset}:${length}:${etag ?? ""}`;
    const shared = this.pending.get(key) ?? this.start(key, offset, length, etag);
    shared.callers += 1;

    const response = await (signal
      ? this.untilAborted(key, shared, signal)
      : shared.response);
    // A copy each, because a caller may transfer its buffer to a worker.
    return { ...response, data: response.data.slice(0) };
  }

  private start(
    key: string,
    offset: number,
    length: number,
    etag?: string,
  ): SharedRequest {
    const controller = new AbortController();
    const shared: SharedRequest = {
      controller,
      callers: 0,
      response: super
        .getBytes(offset, length, controller.signal, etag)
        .finally(() => this.forget(key, shared)),
    };
    this.pending.set(key, shared);
    return shared;
  }

  /** Rejects as soon as this caller aborts. The last caller to abort stops the request. */
  private untilAborted(
    key: string,
    shared: SharedRequest,
    signal: AbortSignal,
  ): Promise<RangeResponse> {
    return new Promise((resolve, reject) => {
      const onAbort = (): void => {
        reject(signal.reason);
        shared.callers -= 1;
        if (shared.callers === 0) {
          // Forget it first, so a retry starts a new request instead of joining this one.
          this.forget(key, shared);
          shared.controller.abort(signal.reason);
        }
      };
      signal.addEventListener("abort", onAbort, { once: true });
      shared.response
        .then(resolve, reject)
        .finally(() => signal.removeEventListener("abort", onAbort));
    });
  }

  private forget(key: string, shared: SharedRequest): void {
    if (this.pending.get(key) === shared) {
      this.pending.delete(key);
    }
  }
}

let protocol: Protocol | undefined;

/**
 * Source URL for a PMTiles file. MapLibre keeps one handler per protocol, so every
 * layer must come through here: a second `addProtocol` would drop these sources.
 */
export function pmtilesSourceUrl(url: string): string {
  if (!protocol) {
    protocol = new Protocol();
    addProtocol("pmtiles", protocol.tile);
  }
  if (!protocol.get(url)) {
    protocol.add(new PMTiles(new SharedRangeSource(url)));
  }
  return `pmtiles://${url}`;
}
