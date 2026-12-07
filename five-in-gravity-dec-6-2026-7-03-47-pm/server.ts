import { execFileSync, spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import express from 'express';
import { createServer as createViteServer } from 'vite';
import { applyMove, formatPlace, replayMoves } from './src/game/rules.ts';
import { runFallbackSearch } from './src/game/fallbackSearch.ts';

const ROOT = process.cwd();
const ENGINE_CPP = path.join(ROOT, 'engine', 'connect5_engine.cpp');
const ENGINE_BIN = path.join(ROOT, 'engine', 'connect5_engine');
const ENGINE_BOOK = path.join(ROOT, 'engine', 'opening_book.txt');
const PORT = Number(process.env.PORT) || 3000;

interface NativeResult {
  move: number;
  score: number;
  depth: number;
  nodes: number;
  nps: number;
  thinkingMs: number;
  source: string;
}

class NativeEngineClient {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private rl: readline.Interface | null = null;
  private lineWaiters: ((line: string) => void)[] = [];
  private queue: Promise<void> = Promise.resolve();
  private ready = false;
  private available = false;

  constructor() {
    this.ensureBinary();
  }

  private isExecutable(filePath: string): boolean {
    try {
      fs.accessSync(filePath, fs.constants.X_OK);
      return true;
    } catch {
      return false;
    }
  }

  private ensureBinary(): void {
    try {
      if (fs.existsSync(ENGINE_BIN)) {
        try {
          fs.chmodSync(ENGINE_BIN, 0o755);
        } catch {
          // ignore chmod error and check X_OK below
        }
      }

      if ((!fs.existsSync(ENGINE_BIN) || !this.isExecutable(ENGINE_BIN)) && fs.existsSync(ENGINE_CPP)) {
        execFileSync(
          'g++',
          ['-O3', '-march=native', '-DNDEBUG', '-std=c++17', '-pthread', ENGINE_CPP, '-o', ENGINE_BIN],
          { cwd: ROOT, stdio: 'pipe' }
        );
        try {
          fs.chmodSync(ENGINE_BIN, 0o755);
        } catch {
          // ignore
        }
      }

      this.available = fs.existsSync(ENGINE_BIN) && this.isExecutable(ENGINE_BIN);
    } catch {
      this.available = false;
    }
  }

  private spawnProcess(): void {
    if (!this.available) return;
    if (this.proc) return;

    const proc = spawn(ENGINE_BIN, [], {
      cwd: ROOT,
      env: { ...process.env, C5_TT_MB: process.env.C5_TT_MB || '64' },
      stdio: ['pipe', 'pipe', 'pipe'],
    });

    const rl = readline.createInterface({ input: proc.stdout, crlfDelay: Infinity });
    rl.on('line', (line) => {
      const waiter = this.lineWaiters.shift();
      if (waiter) waiter(line);
    });

    const cleanup = (errLine: string) => {
      if (this.proc === proc) {
        this.proc = null;
      }
      this.rl?.close();
      this.rl = null;
      this.ready = false;
      while (this.lineWaiters.length > 0) {
        const w = this.lineWaiters.shift();
        if (w) w(errLine);
      }
    };

    proc.stdin.on('error', () => {});
    proc.stdout.on('error', () => {});
    proc.stderr.on('error', () => {});
    proc.on('error', () => cleanup('ERR ENGINE_SPAWN'));
    proc.on('exit', () => cleanup('ERR ENGINE_EXITED'));

    this.proc = proc;
    this.rl = rl;
  }

  private sendAndReadLine(cmd: string, timeoutMs = 10000): Promise<string> {
    return new Promise((resolve, reject) => {
      this.spawnProcess();
      if (!this.proc) {
        reject(new Error('Native engine unavailable'));
        return;
      }
      let settled = false;
      const timer = setTimeout(() => {
        if (!settled) {
          settled = true;
          this.kill();
          reject(new Error('Engine command timeout'));
        }
      }, timeoutMs);

      this.lineWaiters.push((line) => {
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          resolve(line);
        }
      });

      try {
        this.proc.stdin.write(`${cmd}\n`);
      } catch (err) {
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          this.lineWaiters.pop();
          this.kill();
          reject(err instanceof Error ? err : new Error('Engine write failed'));
        }
      }
    });
  }

  private async ensureInitialized(): Promise<void> {
    if (!this.available) throw new Error('Native engine unavailable');
    if (this.ready && this.proc) return;

    const pingLine = await this.sendAndReadLine('READY', 4000);
    if (!pingLine.startsWith('OK')) {
      throw new Error(`Unexpected READY response: ${pingLine}`);
    }
    if (fs.existsSync(ENGINE_BOOK)) {
      await this.sendAndReadLine(`BOOKLOAD ${ENGINE_BOOK}`, 4000);
    }
    this.ready = true;
  }

  public isAvailable(): boolean {
    return this.available;
  }

  public async warmUp(): Promise<void> {
    if (!this.available) return;
    await this.runExclusive(async () => {
      await this.ensureInitialized();
    });
  }

  private runExclusive<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.queue.then(fn, fn);
    this.queue = next.then(
      () => undefined,
      () => undefined
    );
    return next;
  }

  public async findBestMove(moves: readonly number[], budgetMs: number): Promise<NativeResult> {
    return this.runExclusive(async () => {
      await this.ensureInitialized();
      const csv = moves.length === 0 ? '-' : moves.join(',');
      const line = await this.sendAndReadLine(`GO ${csv} ${budgetMs}`, budgetMs + 4000);
      if (!line.startsWith('BESTMOVE ')) {
        throw new Error(`Engine error: ${line}`);
      }
      const tokens = line.trim().split(/\s+/);
      const move = Number(tokens[1]);
      const kv: Record<string, string> = {};
      for (let i = 2; i < tokens.length; i++) {
        const eq = tokens[i].indexOf('=');
        if (eq > 0) {
          kv[tokens[i].slice(0, eq)] = tokens[i].slice(eq + 1);
        }
      }
      return {
        move,
        score: Number(kv.score ?? 0),
        depth: Number(kv.depth ?? 0),
        nodes: Number(kv.nodes ?? 0),
        nps: Number(kv.nps ?? 0),
        thinkingMs: Number(kv.ms ?? 0),
        source: kv.src ?? 'native',
      };
    });
  }

  public async startPonder(moves: readonly number[], maxMs = 25000): Promise<void> {
    if (!this.available) return;
    return this.runExclusive(async () => {
      await this.ensureInitialized();
      const csv = moves.length === 0 ? '-' : moves.join(',');
      await this.sendAndReadLine(`PONDER ${csv} ${maxMs}`, 4000);
    });
  }

  public kill(): void {
    if (this.proc) {
      try {
        this.proc.stdin.write('QUIT\n');
      } catch {
        // ignore
      }
      try {
        this.proc.kill('SIGTERM');
      } catch {
        // ignore
      }
      this.proc = null;
      this.ready = false;
    }
  }
}

async function startServer(): Promise<void> {
  const app = express();
  app.use(express.json({ limit: '64kb' }));

  const nativeEngine = new NativeEngineClient();
  void nativeEngine.warmUp().catch(() => {});

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      engine: nativeEngine.isAvailable() ? 'native' : 'fallback',
    });
  });

  app.post('/api/move', async (req, res) => {
    try {
      const body = req.body as { moves?: unknown; budgetMs?: unknown } | undefined;
      if (!body || !Array.isArray(body.moves)) {
        res.status(400).json({ error: 'moves must be an array of column indices' });
        return;
      }

      const moves = body.moves.map((m) => Number(m));
      const pos = replayMoves(moves);
      if (pos.isTerminal) {
        res.status(400).json({ error: 'Game is already terminal' });
        return;
      }

      const rawBudget = Number(body.budgetMs);
      const budgetMs = Number.isFinite(rawBudget)
        ? Math.min(5900, Math.max(250, Math.round(rawBudget)))
        : 5600;

      let result: NativeResult;
      try {
        result = await nativeEngine.findBestMove(moves, budgetMs);
      } catch {
        const fb = runFallbackSearch(pos, Math.min(budgetMs, 2000));
        result = {
          move: fb.move,
          score: fb.score,
          depth: fb.depth,
          nodes: fb.nodes,
          nps: 0,
          thinkingMs: fb.elapsedMs,
          source: fb.source,
        };
      }

      const row = pos.heights[result.move];
      const nextPos = applyMove(pos, result.move);

      res.json({
        move: result.move,
        row,
        place: formatPlace(result.move, row),
        score: result.score,
        depth: result.depth,
        nodes: result.nodes,
        nps: result.nps,
        thinkingMs: result.thinkingMs,
        source: result.source,
        winner: nextPos.winner,
        winningLine: nextPos.winningLine,
        isDraw: nextPos.isDraw,
        isTerminal: nextPos.isTerminal,
      });

      if (!nextPos.isTerminal && nativeEngine.isAvailable()) {
        void nativeEngine.startPonder(nextPos.moves, 25000).catch(() => {});
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Invalid request';
      res.status(400).json({ error: message });
    }
  });

  app.post('/api/ponder', (req, res) => {
    try {
      const body = req.body as { moves?: unknown } | undefined;
      if (!body || !Array.isArray(body.moves)) {
        res.status(400).json({ error: 'moves must be an array of column indices' });
        return;
      }
      const moves = body.moves.map((m) => Number(m));
      const pos = replayMoves(moves);
      if (!pos.isTerminal && nativeEngine.isAvailable()) {
        void nativeEngine.startPonder(moves, 25000).catch(() => {});
      }
      res.json({ ok: true });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Invalid request';
      res.status(400).json({ error: message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(ROOT, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const server = app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server listening on http://localhost:${PORT}`);
  });

  const shutdown = () => {
    nativeEngine.kill();
    server.close(() => process.exit(0));
  };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
