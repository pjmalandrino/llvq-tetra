/**
 * A size-bounded LRU cache with per-entry expiry, for memoising slow lookups in a browser or in Node.
 *
 * Entries are kept in a Map, whose iteration order is insertion order: a read moves the entry to the end, so the
 * first key is always the least recently used. The size of an entry is given by a function the caller provides
 * (string length by default), and the cache evicts from the front until the total fits under `maxSize`.
 */

export interface LruOptions<V> {
  /** Largest total size kept. */
  maxSize: number;
  /** Milliseconds an entry lives; 0 keeps it until evicted. */
  ttlMs?: number;
  /** Size of one value; defaults to 1 for non-strings and the length for strings. */
  sizeOf?: (value: V) => number;
  /** Called with each evicted or expired entry. */
  onEvict?: (key: string, value: V, reason: EvictReason) => void;
  /** Clock in milliseconds; defaults to Date.now. */
  now?: () => number;
}

export type EvictReason = "size" | "expired" | "deleted" | "cleared";

interface Entry<V> {
  value: V;
  size: number;
  expiresAt: number;
}

export interface LruStats {
  hits: number;
  misses: number;
  evictions: number;
  size: number;
  entries: number;
}

export class LruCache<V> {
  private readonly map = new Map<string, Entry<V>>();
  private readonly maxSize: number;
  private readonly ttlMs: number;
  private readonly sizeOf: (value: V) => number;
  private readonly onEvict?: (key: string, value: V, reason: EvictReason) => void;
  private readonly now: () => number;
  private total = 0;
  private hits = 0;
  private misses = 0;
  private evictions = 0;

  constructor(options: LruOptions<V>) {
    if (!(options.maxSize > 0) || !Number.isFinite(options.maxSize)) {
      throw new RangeError(`maxSize must be a positive number, got ${options.maxSize}`);
    }
    this.maxSize = options.maxSize;
    this.ttlMs = options.ttlMs ?? 0;
    this.sizeOf = options.sizeOf ?? ((v: V) => (typeof v === "string" ? v.length : 1));
    this.onEvict = options.onEvict;
    this.now = options.now ?? Date.now;
  }

  get(key: string): V | undefined {
    const entry = this.map.get(key);
    if (entry === undefined) {
      this.misses++;
      return undefined;
    }
    if (this.isExpired(entry)) {
      this.remove(key, entry, "expired");
      this.misses++;
      return undefined;
    }
    this.map.delete(key);
    this.map.set(key, entry);
    this.hits++;
    return entry.value;
  }

  has(key: string): boolean {
    const entry = this.map.get(key);
    return entry !== undefined && !this.isExpired(entry);
  }

  set(key: string, value: V): boolean {
    const size = this.sizeOf(value);
    if (!(size >= 0) || size > this.maxSize) {
      return false;
    }
    const old = this.map.get(key);
    if (old !== undefined) {
      this.remove(key, old, "deleted");
    }
    const expiresAt = this.ttlMs > 0 ? this.now() + this.ttlMs : Infinity;
    this.map.set(key, { value, size, expiresAt });
    this.total += size;
    this.shrink();
    return true;
  }

  delete(key: string): boolean {
    const entry = this.map.get(key);
    if (entry === undefined) {
      return false;
    }
    this.remove(key, entry, "deleted");
    return true;
  }

  clear(): void {
    for (const [key, entry] of this.map) {
      this.onEvict?.(key, entry.value, "cleared");
    }
    this.map.clear();
    this.total = 0;
  }

  /** Drop every expired entry; returns how many were dropped. */
  prune(): number {
    let dropped = 0;
    for (const [key, entry] of this.map) {
      if (this.isExpired(entry)) {
        this.remove(key, entry, "expired");
        dropped++;
      }
    }
    return dropped;
  }

  async getOrLoad(key: string, load: (key: string) => Promise<V>): Promise<V> {
    const cached = this.get(key);
    if (cached !== undefined) {
      return cached;
    }
    const value = await load(key);
    this.set(key, value);
    return value;
  }

  keys(): string[] {
    return [...this.map.keys()];
  }

  stats(): LruStats {
    return {
      hits: this.hits,
      misses: this.misses,
      evictions: this.evictions,
      size: this.total,
      entries: this.map.size,
    };
  }

  private isExpired(entry: Entry<V>): boolean {
    return entry.expiresAt <= this.now();
  }

  private remove(key: string, entry: Entry<V>, reason: EvictReason): void {
    this.map.delete(key);
    this.total -= entry.size;
    if (reason === "size" || reason === "expired") {
      this.evictions++;
    }
    this.onEvict?.(key, entry.value, reason);
  }

  private shrink(): void {
    for (const [key, entry] of this.map) {
      if (this.total <= this.maxSize) {
        break;
      }
      this.remove(key, entry, "size");
    }
  }
}
