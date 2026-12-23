import type { WatchItem } from "./watchlist";

// Illustrative sweep program for demos: real FDIC certificate numbers, made-up balances.
// Banks were picked from the 2026Q3 snapshot so the program covers every risk band.
export const SAMPLE_PROGRAM: WatchItem[] = [
  { cert: 628, name: "JPMorgan Chase Bank, National Association", balance: 4_000_000 },
  { cert: 9396, name: "Valley National Bank", balance: 2_500_000 },
  { cert: 22134, name: "Cache Valley Bank", balance: 1_200_000 },
  { cert: 14, name: "State Street Bank and Trust Company", balance: 3_000_000 },
  { cert: 18924, name: "Old Glory Bank", balance: 900_000 },
  { cert: 18734, name: "Newtek Bank, National Association", balance: 1_500_000 },
];
