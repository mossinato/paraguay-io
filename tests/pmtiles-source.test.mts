import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

import { config } from "maplibre-gl";

import { SharedRangeSource, pmtilesSourceUrl } from "../src/lib/pmtiles-source.ts";

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});

type SentRequest = { range: string; signal: AbortSignal };

/** Answers after 5 ms, and rejects like the browser when the request is aborted. */
function stubFetch(respond: () => Response): SentRequest[] {
  const sent: SentRequest[] = [];
  globalThis.fetch = (_url, init) => {
    const signal = init?.signal;
    assert.ok(signal, "every request must be cancellable");
    sent.push({ range: new Headers(init?.headers).get("range") ?? "", signal });
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => resolve(respond()), 5);
      signal.addEventListener("abort", () => {
        clearTimeout(timer);
        reject(signal.reason);
      });
    });
  };
  return sent;
}

const bytes = (): Response => new Response(new Uint8Array([1, 2, 3, 4]), { status: 206 });
const newSource = (): SharedRangeSource => new SharedRangeSource("http://test/a.pmtiles");
const ABORTED = { name: "AbortError" };

test("simultaneous reads of one range share a request but not a buffer", async () => {
  const sent = stubFetch(bytes);
  const source = newSource();
  const [first, second, other] = await Promise.all([
    source.getBytes(0, 4),
    source.getBytes(0, 4),
    source.getBytes(4, 4),
  ]);
  assert.deepEqual(sent.map(({ range }) => range), ["bytes=0-3", "bytes=4-7"]);
  assert.notEqual(first.data, second.data);
  assert.deepEqual(new Uint8Array(second.data), new Uint8Array([1, 2, 3, 4]));
  assert.equal(other.data.byteLength, 4);
});

for (const position of ["first", "second"] as const) {
  test(`aborting the ${position} of two callers keeps the request for the other`, async () => {
    const sent = stubFetch(bytes);
    const source = newSource();
    const leaving = new AbortController();
    const staying = new AbortController();
    const signals = position === "first" ? [leaving, staying] : [staying, leaving];
    const reads = signals.map(({ signal }) => source.getBytes(0, 4, signal));
    const [aborted, kept] = position === "first" ? reads : reads.toReversed();
    leaving.abort();
    await assert.rejects(aborted, ABORTED);
    assert.equal((await kept).data.byteLength, 4);
    assert.equal(sent.length, 1);
    assert.equal(sent[0].signal.aborted, false);
  });
}

test("the request is cancelled once every caller has aborted", async () => {
  const sent = stubFetch(bytes);
  const source = newSource();
  const controllers = [new AbortController(), new AbortController()];
  const reads = controllers.map(({ signal }) => source.getBytes(0, 4, signal));
  const rejected = Promise.all(reads.map((read) => assert.rejects(read, ABORTED)));
  controllers[0].abort();
  assert.equal(sent[0].signal.aborted, false);
  controllers[1].abort();
  assert.equal(sent[0].signal.aborted, true);
  await rejected;
  assert.equal(sent.length, 1);
});

test("a caller without a signal keeps the request alive", async () => {
  const sent = stubFetch(bytes);
  const source = newSource();
  const controller = new AbortController();
  const kept = source.getBytes(0, 4);
  const aborted = source.getBytes(0, 4, controller.signal);
  controller.abort();
  await assert.rejects(aborted, ABORTED);
  assert.equal((await kept).data.byteLength, 4);
  assert.equal(sent[0].signal.aborted, false);
});

test("a retry right after an abort sends a new request that others can share", async () => {
  const sent = stubFetch(bytes);
  const source = newSource();
  const controller = new AbortController();
  const aborted = assert.rejects(source.getBytes(0, 4, controller.signal), ABORTED);
  controller.abort();
  const retry = source.getBytes(0, 4, new AbortController().signal);
  await aborted;
  // The cancelled request has settled by now and must not have dropped the new one.
  const joined = source.getBytes(0, 4, new AbortController().signal);
  assert.equal((await retry).data.byteLength, 4);
  assert.equal((await joined).data.byteLength, 4);
  assert.deepEqual(sent.map(({ signal }) => signal.aborted), [true, false]);
});

test("an aborted signal sends nothing, and a late abort changes nothing", async () => {
  const sent = stubFetch(bytes);
  const source = newSource();
  await assert.rejects(source.getBytes(0, 4, AbortSignal.abort()), ABORTED);
  assert.equal(sent.length, 0);

  const controller = new AbortController();
  await source.getBytes(0, 4, controller.signal);
  controller.abort();
  assert.equal(sent[0].signal.aborted, false);
  assert.equal((await source.getBytes(0, 4)).data.byteLength, 4);
});

test("a failed request is not remembered", async () => {
  let calls = 0;
  stubFetch(() => (++calls === 1 ? new Response(null, { status: 500 }) : bytes()));
  const source = newSource();
  await assert.rejects(source.getBytes(0, 4));
  assert.equal((await source.getBytes(0, 4)).data.byteLength, 4);
});

test("every tile file goes through one shared handler", () => {
  const url = (name: string) => `https://example.test/${name}.pmtiles`;
  assert.equal(pmtilesSourceUrl(url("roads")), `pmtiles://${url("roads")}`);
  const handler = config.REGISTERED_PROTOCOLS.pmtiles;
  pmtilesSourceUrl(url("businesses"));
  pmtilesSourceUrl(url("roads"));
  assert.equal(config.REGISTERED_PROTOCOLS.pmtiles, handler);
});
