// Copy this file to supabase_config.js (gitignored -- see .gitignore) and
// fill in the project you want THIS deployment to push replay records to.
// Blank/missing supabase_config.js = Supabase sync disabled; nothing else
// needs to change (see main.js). Deliberately a separate file from
// main.js: a dev checkout and a production deployment point at different
// Supabase projects, and keeping the credentials out of main.js means
// copying/syncing main.js between them (e.g. per web/HUGO_INTEGRATION.md)
// never carries the wrong project's credentials along with it.
//
// The anon key is meant to be public (safe to ship in plain client JS --
// see supabase_sink.js's own docstring for why), but it's still specific
// to one project, which is the thing this file exists to keep swappable.
export const SUPABASE_URL = "";
export const SUPABASE_ANON_KEY = "";
