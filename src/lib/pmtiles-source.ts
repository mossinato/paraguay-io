import { FetchSource, type RangeResponse } from "pmtiles";

/**
 * Sends one request when several callers want the same bytes at the same time.
 *
 * MapLibre often asks for one tile twice at once. Chrome's cache can then answer
 * the second range request with status 206 and an empty body, which fails the tile.
 */
export class SharedRangeSource extends FetchSource {
  private readonly pending = new Map<string, Promise<RangeResponse>>();

  override async getBytes(
    offset: number,
    length: number,
    signal?: AbortSignal,
    etag?: string,
  ): Promise<RangeResponse> {
    const key = `${offset}:${length}:${etag ?? ""}`;
    let request = this.pending.get(key);
    if (!request) {
      // No signal here: one caller must not cancel the request for the others.
      request = super
        .getBytes(offset, length, undefined, etag)
        .finally(() => this.pending.delete(key));
      this.pending.set(key, request);
    }
    const response = await request;
    signal?.throwIfAborted();
    // A copy each, because a caller may transfer its buffer to a worker.
    return { ...response, data: response.data.slice(0) };
  }
}
