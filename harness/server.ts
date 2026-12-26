import { readFile } from "node:fs/promises";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

const PAGE_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "page");

const MIME: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
};

export interface HarnessServer {
  url: string;
  close: () => Promise<void>;
}

export async function startServer(): Promise<HarnessServer> {
  const server = http.createServer(async (req, res) => {
    const pathname = decodeURIComponent(new URL(req.url ?? "/", "http://127.0.0.1").pathname);
    const relative = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
    const filePath = path.resolve(PAGE_DIR, relative);
    const relToPage = path.relative(PAGE_DIR, filePath);

    if (relToPage.startsWith("..") || path.isAbsolute(relToPage)) {
      res.writeHead(403);
      res.end("forbidden");
      return;
    }

    try {
      const body = await readFile(filePath);
      res.writeHead(200, {
        "content-type": MIME[path.extname(filePath)] ?? "application/octet-stream",
        "cache-control": "no-store",
      });
      res.end(body);
    } catch {
      res.writeHead(404);
      res.end("not found");
    }
  });

  const listening = Promise.withResolvers<void>();
  server.once("error", listening.reject);
  server.listen(0, "127.0.0.1", () => listening.resolve());
  await listening.promise;

  const address = server.address();
  if (!address || typeof address === "string") {
    throw new Error("failed to bind harness server");
  }

  return {
    url: `http://127.0.0.1:${address.port}/`,
    close: async () => {
      const closed = Promise.withResolvers<void>();
      server.close((err) => (err ? closed.reject(err) : closed.resolve()));
      await closed.promise;
    },
  };
}
