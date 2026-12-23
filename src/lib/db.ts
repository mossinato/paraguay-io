import { Pool } from "pg";

let pool: Pool | undefined;

function getPool(): Pool | undefined {
  const connectionString = process.env.DATABASE_URL;
  if (!connectionString) {
    return undefined;
  }
  pool ??= new Pool({
    connectionString,
    max: 5,
    connectionTimeoutMillis: 2_000,
  });
  return pool;
}

export type DatabaseHealth =
  | { ok: true; postgis: string | null }
  | { ok: false; error: string };

export async function checkDatabase(): Promise<DatabaseHealth> {
  const db = getPool();
  if (!db) {
    return { ok: false, error: "DATABASE_URL is not set" };
  }
  try {
    const { rows } = await db.query<{ postgis: string | null }>(
      "select (select extversion from pg_extension where extname = 'postgis') as postgis",
    );
    return { ok: true, postgis: rows[0]?.postgis ?? null };
  } catch (error) {
    return {
      ok: false,
      error: error instanceof Error ? error.message : String(error),
    };
  }
}
