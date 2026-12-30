package acemusic

import (
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"

	"github.com/llm-init/llm-init/internal/config"
)

func legacyFile(t *testing.T, path string, value any) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatal(err)
	}
	if err := save(path, value); err != nil {
		t.Fatal(err)
	}
}

func TestPersonalLibrary(t *testing.T) {
	const workspace, playlist = "100000000001", "200000000002"
	def, custom, removed := newID(), newID(), newID()
	dir := t.TempDir()
	for id, ws := range map[string]string{def: defaultID, custom: workspace} {
		legacyFile(t, filepath.Join(dir, id, "session.json"), object{"id": id, "order": 1, "status": "complete"})
		legacyFile(t, filepath.Join(dir, id, "song.json"), object{"workspace": ws, "title": "Song"})
	}
	legacyFile(t, filepath.Join(dir, removed, "song.json"), object{"workspace": workspace})
	library := object{
		"workspaces": []object{{"id": defaultID}, {"id": workspace}},
		"playlists":  []object{{"id": playlist, "songs": []string{def, removed, custom}}},
	}
	legacyFile(t, filepath.Join(dir, "library.json"), library)
	audio := filepath.Join(dir, def, "audio.f32")
	if err := os.WriteFile(audio, []byte("unchanged"), 0600); err != nil {
		t.Fatal(err)
	}
	var moved atomic.Bool
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/library":
			// The other user visits first. Each user gets a private default.
			if r.Method == http.MethodPost {
				rows := library["workspaces"].([]object)
				id := "bob-private"
				if len(rows) == 3 {
					id = "alice-private"
				}
				library["workspaces"] = append(rows, object{"id": id})
			}
			writeJSON(w, 200, library)
		case "/api/sessions":
			q := r.URL.Query()
			if q.Get("workspace") == "" && moved.Load() {
				t.Error("unexpected full library scan after migration")
			}
			ws := defaultID
			if moved.Load() {
				ws = "alice-private"
			}
			var rows []object
			for _, row := range []object{{"id": def, "workspace": ws}, {"id": custom, "workspace": workspace}} {
				if ws := q.Get("workspace"); ws != "" && ws != row["workspace"] {
					continue
				}
				rows = append(rows, row)
				if q.Get("media") == "1" {
					rows = append(rows, object{"media": "image", "song": object{"id": row["id"]}})
				}
			}
			writeJSON(w, 200, object{"sessions": rows})
		case "/api/sessions/" + def + "/song":
			if body := decode(r); len(body) != 1 || body["workspace"] != "alice-private" || moved.Swap(true) {
				t.Error("unexpected song edit", body)
			}
			writeJSON(w, 200, object{})
		case "/api/sessions/" + def + "/mp3":
			writeJSON(w, 200, object{"ok": true})
		default:
			t.Errorf("unexpected upstream request %v", r.URL)
			w.WriteHeader(404)
		}
	})
	b.dir = filepath.Join(t.TempDir(), "acemusic")
	b.cfg.LegacyOwner, b.cfg.LegacyDir = "alice", dir
	if err := b.open(); err != nil {
		t.Fatal(err)
	}
	d := b.snapshot()
	if len(d.Owners) != 2 || d.Owners[def] != "alice" || d.Owners[custom] != "alice" ||
		d.Workspaces[workspace] != "alice" || d.Playlists[playlist] != "alice" ||
		d.Workspaces[defaultID] != "" || len(d.Defaults) != 0 || len(d.Jobs) != 0 {
		t.Fatal(d)
	}
	if data, err := os.ReadFile(audio); err != nil || string(data) != "unchanged" {
		t.Fatal(string(data), err)
	}
	other := web(t, b, "bob", "library", "", 200)
	if len(list(other["workspaces"])) != 1 || len(list(other["playlists"])) != 0 {
		t.Fatal(other)
	}
	web(t, b, "bob", "sessions/"+def+"/mp3", "", 404)
	web(t, b, "bob", "sessions?workspace="+workspace, "", 404)
	web(t, b, "bob", "sessions?playlist="+playlist, "", 404)
	if rows := web(t, b, "bob", "sessions", "", 200); len(list(rows["sessions"])) != 0 {
		t.Fatal(rows)
	}
	own := web(t, b, "alice", "library", "", 200)
	if !moved.Load() {
		t.Fatal("legacy default song left in the daemon default")
	}
	if len(list(own["workspaces"])) != 2 || b.snapshot().Defaults["alice"] != "alice-private" ||
		len(list(own["playlists"])) != 1 || len(list(list(own["playlists"])[0].(object)["songs"])) != 2 {
		t.Fatal(own)
	}
	web(t, b, "alice", "sessions/"+def+"/mp3", "", 200)
	if err := b.open(); err != nil {
		t.Fatal(err)
	}
	for _, ws := range []string{defaultID, "alice-private", workspace} {
		want := def
		if ws == workspace {
			want = custom
		}
		page := web(t, b, "alice", "sessions?workspace="+ws+"&media=1", "", 200)
		rows := list(page["sessions"])
		if len(rows) != 2 || rows[0].(object)["id"] != want || rows[1].(object)["song"].(object)["id"] != want {
			t.Fatal(page)
		}
	}
}

func TestPersonalLibraryMoveRetry(t *testing.T) {
	var first, second atomic.Int32
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/sessions":
			rows := []object{{"id": "s_bob"}, {"id": "second"}}
			if first.Load() == 0 {
				rows = append([]object{{"id": "s_alice"}}, rows...)
			}
			if r.URL.Query().Get("workspace") == "ws_alice" {
				rows = []object{{"id": "s_alice"}, {"id": "second"}}
			}
			writeJSON(w, 200, object{"sessions": rows})
		case "/api/sessions/s_alice/song":
			first.Add(1)
		case "/api/sessions/second/song":
			if second.Add(1) == 1 {
				w.WriteHeader(503)
			}
		default:
			t.Error("unexpected edit or workspace creation", r.URL)
			w.WriteHeader(400)
		}
	})
	seedLibrary(b)
	b.state.Owners["second"] = "alice"
	b.state.PendingDefaultOwner = "alice"
	if err := b.commitLocked(b.state); err != nil {
		t.Fatal(err)
	}
	const page = "sessions?workspace=default&media=1"
	web(t, b, "alice", page, "", 503)
	if err := b.open(); err != nil || b.snapshot().PendingDefaultOwner != "alice" {
		t.Fatal("lost pending move", err)
	}
	web(t, b, "alice", page, "", 200)
	if first.Load() != 1 || second.Load() != 2 || b.snapshot().PendingDefaultOwner != "" {
		t.Fatal("unexpected move attempts", first.Load(), second.Load())
	}
}

func TestPersonalLibraryOnce(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "versions")
	cfg := config.ACEMusicOptions{LegacyOwner: "alice", LegacyDir: dir}
	fresh := New(cfg, "music", t.TempDir())
	if err := fresh.open(); err != nil {
		t.Fatal(err)
	}
	// The default workspace needs neither library.json nor song.json.
	id := newID()
	legacyFile(t, filepath.Join(dir, id, "session.json"), object{"id": id, "order": 0, "status": "complete"})
	if err := fresh.open(); err != nil || len(fresh.snapshot().Owners) != 0 {
		t.Fatal("fresh install picked up an unowned song on restart", err)
	}
	d := fresh.snapshot().clone()
	d.Owners[id] = "bob"
	if err := fresh.commitLocked(d); err != nil {
		t.Fatal(err)
	}
	// Simulate losing the entire console directory while retaining shared songs.
	if err := os.Rename(fresh.dir, fresh.dir+".backup"); err != nil {
		t.Fatal(err)
	}
	if err := fresh.open(); err == nil {
		t.Fatal("claimed shared songs after loss of the ownership index")
	}
	if _, err := os.Stat(filepath.Join(fresh.dir, "library.json")); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("recreated missing index", err)
	}
}

func TestPersonalLibraryInterruptedSave(t *testing.T) {
	dir, id := t.TempDir(), newID()
	legacyFile(t, filepath.Join(dir, id, "session.json"), object{"id": id, "order": 0, "status": "complete"})
	b := New(config.ACEMusicOptions{LegacyOwner: "alice", LegacyDir: dir}, "music", t.TempDir())
	legacyFile(t, filepath.Join(b.dir, ".save-123456"), object{})
	if err := b.open(); err != nil || b.snapshot().Owners[id] != "alice" {
		t.Fatal("default song not imported", err)
	}
	// An existing shared index must also work before its first marker write.
	marker := filepath.Join(dir, ".acemusic-shared")
	if err := os.Remove(marker); err != nil {
		t.Fatal(err)
	}
	b.cfg.LegacyOwner = "bob"
	legacyFile(t, filepath.Join(dir, "library.json"), object{"invalid": true})
	if err := b.open(); err != nil || b.snapshot().Owners[id] != "alice" {
		t.Fatal("existing ownership changed on restart", err)
	}
	if _, err := os.Stat(marker); err != nil {
		t.Fatal("missing shared marker", err)
	}
}

func TestPersonalLibraryFailsClosed(t *testing.T) {
	for _, name := range []string{"owner", "collection", "session", "workspace", "symlink", "lost index", "unknown file"} {
		t.Run(name, func(t *testing.T) {
			dir, id := t.TempDir(), newID()
			b := New(config.ACEMusicOptions{LegacyOwner: "alice", LegacyDir: dir}, "music", t.TempDir())
			path := filepath.Join(dir, id, "session.json")
			valid := object{"id": id, "order": 0, "status": "complete"}
			legacyFile(t, path, valid)
			switch name {
			case "owner":
				b.cfg.LegacyOwner = "../alice"
			case "collection":
				legacyFile(t, filepath.Join(dir, "library.json"), object{"workspaces": []object{{"id": "../x"}}, "playlists": []object{}})
			case "session":
				legacyFile(t, path, object{"id": newID(), "order": 0, "status": "complete"})
			case "workspace":
				legacyFile(t, filepath.Join(dir, id, "song.json"), object{"workspace": "123456789abc"})
			case "symlink":
				if err := os.Symlink(path, filepath.Join(dir, id, "song.json")); err != nil {
					t.Fatal(err)
				}
			case "lost index":
				if err := os.MkdirAll(filepath.Join(b.dir, promptsPath), 0700); err != nil {
					t.Fatal(err)
				}
			case "unknown file":
				legacyFile(t, filepath.Join(b.dir, ".save-other"), object{})
			}
			if err := b.open(); err == nil {
				t.Fatal("invalid source accepted")
			}
			if _, err := os.Stat(filepath.Join(b.dir, "library.json")); !errors.Is(err, os.ErrNotExist) {
				t.Fatal("unexpected snapshot", err)
			}
			if name == "session" {
				legacyFile(t, path, valid)
				if err := b.open(); err != nil || b.snapshot().Owners[id] != "alice" {
					t.Fatal("retry failed", err)
				}
			}
		})
	}
}
