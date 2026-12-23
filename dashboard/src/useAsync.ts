import { useEffect, useState } from "react";

const cache = new Map<string, unknown>();

/** Fetch once per key and cache for the session (model metadata and results don't change while the app runs). */
export function useAsync<T>(key: string, fn: () => Promise<T>) {
  const [data, setData] = useState<T | undefined>(() => cache.get(key) as T | undefined);
  const [error, setError] = useState<string>();
  useEffect(() => {
    if (cache.has(key)) return;
    let live = true;
    fn()
      .then((d) => {
        cache.set(key, d);
        if (live) setData(d);
      })
      .catch((e: Error) => live && setError(e.message));
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return { data, error };
}
