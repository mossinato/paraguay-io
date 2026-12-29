import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

import { SharedRangeSource } from "../src/lib/pmtiles-source.ts";

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});

function stubFetch(respond: () => Response): string[] {
  const ranges: string[] = [];
  globalThis.fetch = async (_url, init) => {
    ranges.push(new Headers(init?.headers).get("range") ?? "");
    await new Promise((resolve) => setTimeout(resolve, 5));
    return respond();
  };
  return ranges;
}

const bytes = (): Response => new Response(new Uint8Array([1, 2, 3, 4]), { status: 206 });

test("simultaneous reads of one range share a request but not a buffer", async () => {
  const ranges = stubFetch(bytes);
  const source = new SharedRangeSource("http://test/a.pmtiles");
  const [first, second, other] = await Promise.all([
    source.getBytes(0, 4),
    source.getBytes(0, 4),
    source.getBytes(4, 4),
  ]);
  assert.deepEqual(ranges, ["bytes=0-3", "bytes=4-7"]);
  assert.notEqual(first.data, second.data);
  assert.deepEqual(new Uint8Array(second.data), new Uint8Array([1, 2, 3, 4]));
  assert.equal(other.data.byteLength, 4);
});

test("one aborted caller does not cancel the others", async () => {
  stubFetch(bytes);
  const source = new SharedRangeSource("http://test/a.pmtiles");
  const controller = new AbortController();
  const aborted = source.getBytes(0, 4, controller.signal);
  const kept = source.getBytes(0, 4);
  controller.abort();
  await assert.rejects(aborted, { name: "AbortError" });
  assert.equal((await kept).data.byteLength, 4);
});

test("a failed request is not remembered", async () => {
  let calls = 0;
  stubFetch(() => (++calls === 1 ? new Response(null, { status: 500 }) : bytes()));
  const source = new SharedRangeSource("http://test/a.pmtiles");
  await assert.rejects(source.getBytes(0, 4));
  assert.equal((await source.getBytes(0, 4)).data.byteLength, 4);
});
