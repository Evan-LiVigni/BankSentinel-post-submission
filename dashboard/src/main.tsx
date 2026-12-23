import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { addCollection } from "@iconify/react";
import gravity from "@iconify-json/gravity-ui/icons.json";
import "./index.css";
import App from "./App";

// Bundle the gravity-ui icon set so the dashboard works offline.
addCollection(gravity);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
