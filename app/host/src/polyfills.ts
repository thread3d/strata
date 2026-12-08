/**
 * Runtime builtins the UI uses that Big Sur's WKWebView does not have.
 *
 * The webview is the system WebKit, which on this Mac is older than the Safari app beside it (Safari
 * updates carry their own).  Object.hasOwn, structuredClone and crypto.randomUUID all arrived in
 * WebKit 15.4; without them the app throws on its first render and the shell's error boundary hides
 * the whole window.  esbuild lowers syntax to the build target but never polyfills builtins, so they
 * live here and main.tsx imports this first.
 */
const g = globalThis as unknown as Record<string, any>;

if (typeof g.Object.hasOwn !== 'function') {
  g.Object.hasOwn = (obj: unknown, key: PropertyKey): boolean =>
    Object.prototype.hasOwnProperty.call(obj, key);
}

if (typeof g.structuredClone !== 'function') {
  const clone = (value: any, seen: Map<any, any>): any => {
    if (value === null || typeof value !== 'object') return value;
    if (seen.has(value)) return seen.get(value);
    if (value instanceof Date) return new Date(value.getTime());
    if (value instanceof RegExp) return new RegExp(value.source, value.flags);
    if (Array.isArray(value)) {
      const out: any[] = [];
      seen.set(value, out);
      for (const item of value) out.push(clone(item, seen));
      return out;
    }
    if (value instanceof Map) {
      const out = new Map();
      seen.set(value, out);
      value.forEach((v, k) => out.set(clone(k, seen), clone(v, seen)));
      return out;
    }
    if (value instanceof Set) {
      const out = new Set();
      seen.set(value, out);
      value.forEach((v) => out.add(clone(v, seen)));
      return out;
    }
    if (ArrayBuffer.isView(value) || value instanceof ArrayBuffer) {
      const Ctor = (value as any).constructor;
      return value instanceof ArrayBuffer ? value.slice(0) : new Ctor(value as any);
    }
    const out: Record<string, any> = Object.create(Object.getPrototypeOf(value));
    seen.set(value, out);
    for (const key of Object.keys(value)) out[key] = clone(value[key], seen);
    return out;
  };
  g.structuredClone = <T,>(value: T): T => clone(value, new Map());
}

if (!g.crypto || typeof g.crypto.randomUUID !== 'function') {
  const uuid = (): string => {
    const bytes = new Uint8Array(16);
    // crypto.getRandomValues has been in WebKit since 2008; only randomUUID is new.
    g.crypto.getRandomValues(bytes);
    bytes[6] = (bytes[6] & 0x0f) | 0x40;   // version 4
    bytes[8] = (bytes[8] & 0x3f) | 0x80;   // variant 10
    const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0'));
    return `${hex.slice(0, 4).join('')}-${hex.slice(4, 6).join('')}-${hex.slice(6, 8).join('')}-`
      + `${hex.slice(8, 10).join('')}-${hex.slice(10, 16).join('')}`;
  };
  try {
    Object.defineProperty(g.crypto, 'randomUUID', { value: uuid, configurable: true, writable: true });
  } catch {
    g.crypto.randomUUID = uuid;
  }
}

// ES2022/2023 additions (WebKit 15.4-17): at()/findLast()/toSorted() and friends.
const proto = (name: string): any => (g as any)[name].prototype;
const define = (target: any, name: string, value: any) => {
  if (typeof target[name] !== 'function') {
    Object.defineProperty(target, name, { value, configurable: true, writable: true });
  }
};

define(proto('Array'), 'at', function at(this: any[], index: number) {
  const len = this.length;
  const i = Math.trunc(index) || 0;
  return this[i < 0 ? len + i : i];
});
define(proto('String'), 'at', function at(this: string, index: number) {
  const i = Math.trunc(index) || 0;
  const s = String(this);
  return s[i < 0 ? s.length + i : i];
});
define(proto('Array'), 'findLast', function findLast(this: any[], fn: any, thisArg?: any) {
  for (let i = this.length - 1; i >= 0; i -= 1) if (fn.call(thisArg, this[i], i, this)) return this[i];
  return undefined;
});
define(proto('Array'), 'findLastIndex', function findLastIndex(this: any[], fn: any, thisArg?: any) {
  for (let i = this.length - 1; i >= 0; i -= 1) if (fn.call(thisArg, this[i], i, this)) return i;
  return -1;
});
define(proto('Array'), 'toSorted', function toSorted(this: any[], cmp?: any) {
  return Array.from(this).sort(cmp);
});
define(proto('Array'), 'toReversed', function toReversed(this: any[]) {
  return Array.from(this).reverse();
});
define(proto('Array'), 'toSpliced', function toSpliced(this: any[], start: number, deleteCount?: number, ...items: any[]) {
  const copy = Array.from(this);
  copy.splice(start, deleteCount === undefined ? copy.length : deleteCount, ...items);
  return copy;
});
define(proto('Array'), 'with', function withAt(this: any[], index: number, value: any) {
  const copy = Array.from(this);
  const i = index < 0 ? copy.length + index : index;
  copy[i] = value;
  return copy;
});
// There is no global TypedArray constructor: its prototype is the one Uint8Array inherits from.
define(Object.getPrototypeOf(Uint8Array.prototype), 'at', function at(this: any, index: number) {
  return (Array.prototype as any).at.call(this, index);
});

export {};
