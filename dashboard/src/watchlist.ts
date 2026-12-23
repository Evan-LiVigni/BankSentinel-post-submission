// Sweep-program watchlist: partner banks and the client cash placed at each.
// Kept in localStorage so it survives reloads; no account needed.
import { useCallback, useEffect, useState } from "react";

export interface WatchItem {
  cert: number;
  name: string;
  balance: number; // dollars of client cash swept to this bank
}

const KEY = "banksentinel.watchlist";

function load(): WatchItem[] {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? "[]");
  } catch {
    return [];
  }
}

export function useWatchlist() {
  const [items, setItems] = useState<WatchItem[]>(load);

  useEffect(() => {
    localStorage.setItem(KEY, JSON.stringify(items));
  }, [items]);

  const add = useCallback((cert: number, name: string, balance = 1_000_000) => {
    setItems((xs) => (xs.some((x) => x.cert === cert) ? xs : [...xs, { cert, name, balance }]));
  }, []);
  const remove = useCallback((cert: number) => setItems((xs) => xs.filter((x) => x.cert !== cert)), []);
  const setBalance = useCallback(
    (cert: number, balance: number) => setItems((xs) => xs.map((x) => (x.cert === cert ? { ...x, balance } : x))),
    [],
  );
  const replace = useCallback((next: WatchItem[]) => setItems(next), []);

  return { items, add, remove, setBalance, replace, has: (cert: number) => items.some((x) => x.cert === cert) };
}

export type Watchlist = ReturnType<typeof useWatchlist>;
