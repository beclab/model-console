package acemusic

import (
	"context"
	"encoding/json"
	"errors"
	"maps"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// Workspace functions run under the user's lock. ACE returns the whole
// library after a mutation. A create appends its new collection last.
func (b *Backend) defaultWorkspace(ctx context.Context, user string) (string, error) {
	if ws := b.snapshot().Defaults[user]; ws != "" {
		return ws, nil
	}
	_, id, err := b.createCollection(ctx, user, workspaceList, object{"action": "create_workspace", nameField: "Music"}, true)
	return id, err
}

func (b *Backend) workspace(ctx context.Context, user string, v any) (string, error) {
	if v == nil || v == "" || v == defaultID {
		return b.defaultWorkspace(ctx, user)
	}
	id := text(v)
	if b.snapshot().Workspaces[id] != user {
		return "", upstreamError(404)
	}
	return id, nil
}

func mapDefault(out object, ws string) {
	if out == nil || ws == "" {
		return
	}
	if out[workspaceField] == ws {
		out[workspaceField] = defaultID
	}
	if song, ok := out[songField].(object); ok && song[workspaceField] == ws {
		song[workspaceField] = defaultID
	}
}

func (b *Backend) createCollection(ctx context.Context, user, kind string, body object, primary bool) (object, string, error) {
	var out object
	if err := b.call(ctx, "library", body, &out); err != nil {
		return nil, "", err
	}
	rows := list(out[kind])
	if len(rows) == 0 {
		return nil, "", upstreamError(502)
	}
	item, _ := rows[len(rows)-1].(object)
	id := text(item["id"])
	if !idPattern.MatchString(id) || id == defaultID {
		return nil, "", upstreamError(502)
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	d := b.state.clone()
	owners := d.Workspaces
	if kind == playlistList {
		owners = d.Playlists
	}
	if owners[id] != "" {
		return nil, "", upstreamError(502)
	}
	owners[id] = user
	if primary {
		d.Defaults[user] = id
	}
	return out, id, b.commitLocked(d)
}

func (d database) filterLibrary(out object, user string) object {
	workspaces, playlists := []object{}, []object{}
	for _, entry := range list(out[workspaceList]) {
		ws, _ := entry.(object)
		id := text(ws["id"])
		if d.Workspaces[id] != user {
			continue
		}
		if id == d.Defaults[user] {
			ws["id"] = defaultID
			workspaces = append([]object{ws}, workspaces...)
		} else {
			workspaces = append(workspaces, ws)
		}
	}
	for _, entry := range list(out[playlistList]) {
		pl, _ := entry.(object)
		if d.Playlists[text(pl["id"])] == user {
			pl["songs"] = ownedIDs(pl["songs"], d.Owners, user)
			playlists = append(playlists, pl)
		}
	}
	return object{workspaceList: workspaces, playlistList: playlists}
}

func (b *Backend) library(ctx context.Context, user string, body object) (object, error) {
	ws, err := b.defaultWorkspace(ctx, user)
	if err != nil {
		return nil, err
	}
	d := b.snapshot()
	var out object
	if body == nil {
		err = b.call(ctx, "library", nil, &out)
		return d.filterLibrary(out, user), err
	}
	action, id := text(body["action"]), text(body["id"])
	switch action {
	case "create_workspace", "create_playlist":
		kind := strings.TrimPrefix(action, "create_") + "s"
		out, _, err = b.createCollection(ctx, user, kind, body, false)
		return b.snapshot().filterLibrary(out, user), err
	case deleteWorkspace, "rename_workspace":
		if id == defaultID {
			id = ws
			body["id"] = id
		}
		if d.Workspaces[id] != user {
			return nil, upstreamError(404)
		}
		if action == deleteWorkspace {
			if id == ws {
				return nil, upstreamError(403)
			}
			if err = b.moveSongs(ctx, user, id, ws); err != nil {
				return nil, err
			}
		}
	case "delete_playlist", "rename_playlist", "add_song", "remove_song":
		if d.Playlists[id] != user {
			return nil, upstreamError(404)
		}
		if (action == "add_song" || action == "remove_song") && d.Owners[text(body[songField])] != user {
			return nil, upstreamError(404)
		}
	case deleteSongAction:
		if d.Owners[id] != user {
			return nil, upstreamError(404)
		}
		out, err = b.deleteSong(ctx, user, id)
		return b.snapshot().filterLibrary(out, user), err
	default:
		return nil, upstreamError(403)
	}
	if err = b.call(ctx, "library", body, &out); err != nil {
		return nil, err
	}
	if action == deleteWorkspace || action == "delete_playlist" {
		b.mu.Lock()
		d = b.state.clone()
		if action == deleteWorkspace {
			delete(d.Workspaces, id)
		} else {
			delete(d.Playlists, id)
		}
		err = b.commitLocked(d)
		b.mu.Unlock()
	}
	return d.filterLibrary(out, user), err
}

func (b *Backend) moveSongs(ctx context.Context, user, from, to string) error {
	d := b.snapshot()
	// Collect before changing membership: migrating while paginating would
	// shift the offsets and skip songs.
	var ids []string
	err := b.pages(ctx, url.Values{workspaceField: {from}}, func(row object) bool {
		if id := text(row["id"]); d.Owners[id] == user {
			ids = append(ids, id)
		}
		return true
	})
	if err != nil {
		return err
	}
	for _, id := range ids {
		if err = b.call(ctx, "sessions/"+id+"/song", object{workspaceField: to}, nil); err != nil {
			return err
		}
	}
	return nil
}

// Keep the completion receipt and the download mapping until ACE has
// confirmed deletion. A lost response is resolved by probing on restart.
func (b *Backend) deleteSong(ctx context.Context, user, sid string) (object, error) {
	b.mu.Lock()
	d := b.state.clone()
	if d.active(sid) {
		b.mu.Unlock()
		return nil, upstreamError(409)
	}
	if d.Owners[sid] != user {
		b.mu.Unlock()
		return nil, upstreamError(404)
	}
	d.PendingDeletes[sid] = user
	err := b.commitLocked(d)
	b.mu.Unlock()
	if err != nil {
		return nil, err
	}
	var out object
	err = b.call(ctx, "library", object{"action": deleteSongAction, "id": sid}, &out)
	if err == nil {
		return out, b.finishDelete(sid, true)
	}
	var status upstreamError
	if errors.As(err, &status) && status < 500 {
		if e := b.finishDelete(sid, false); e != nil {
			return nil, e
		}
	}
	return nil, err
}

func (b *Backend) finishDelete(sid string, deleted bool) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	d := b.state.clone()
	delete(d.PendingDeletes, sid)
	if deleted {
		for id, j := range d.Jobs {
			if j.Session == sid {
				j.Deleted = true
				j.Song = nil
				d.Jobs[id] = j
			}
		}
		delete(d.Owners, sid)
		for id, a := range d.Downloads {
			if a.Session == sid {
				delete(d.Downloads, id)
			}
		}
	}
	return b.commitLocked(d)
}

func (b *Backend) recoverDeletion(ctx context.Context, sid, user string) {
	unlock := b.lockUser(user)
	defer unlock()
	if b.snapshot().PendingDeletes[sid] != user {
		return
	}
	err := b.call(ctx, "sessions/"+sid, nil, nil)
	if err == nil || errors.Is(err, upstreamError(404)) {
		_ = b.finishDelete(sid, err != nil)
	}
}

func (b *Backend) pages(ctx context.Context, q url.Values, visit func(object) bool) error {
	for offset := 0; ; offset += 20 {
		q.Set("offset", strconv.Itoa(offset))
		var page struct {
			Sessions []object
			More     bool
		}
		if err := b.call(ctx, "sessions?"+q.Encode(), nil, &page); err != nil {
			return err
		}
		for _, row := range page.Sessions {
			if !visit(row) {
				return nil
			}
		}
		if !page.More {
			return nil
		}
		if len(page.Sessions) == 0 {
			return upstreamError(502)
		}
	}
}

func (b *Backend) historyRow(ctx context.Context, sid string) (object, error) {
	var result object
	err := b.pages(ctx, url.Values{}, func(row object) bool {
		if text(row["id"]) == sid {
			result = row
			return false
		}
		return true
	})
	if err == nil && result == nil {
		err = upstreamError(404)
	}
	return result, err
}

func (d database) historyFilter(user string, q url.Values) (string, int, error) {
	if id := q.Get("playlist"); id != "" && d.Playlists[id] != user {
		return "", 0, upstreamError(404)
	}
	offset := 0
	if raw := q.Get("offset"); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n < 0 {
			return "", 0, upstreamError(400)
		}
		offset = n
	}
	ws := q.Get(workspaceField)
	if ws == defaultID || ws == d.Defaults[user] && ws != "" {
		// Include owned songs left in the daemon's default by an interrupted
		// workspace removal. Never trust membership alone for authorization.
		q.Del(workspaceField)
		ws = defaultID
	} else if ws != "" && d.Workspaces[ws] != user {
		return "", 0, upstreamError(404)
	}
	return ws, offset, nil
}

func (b *Backend) history(ctx context.Context, user string, q url.Values) (object, error) {
	d := b.snapshot()
	ws, offset, err := d.historyFilter(user, q)
	if err != nil {
		return nil, err
	}
	media := q.Get("media") == "1"
	model, wantSource := q.Get(modelField), q.Get("source") == "1"
	if media {
		// The upstream model list covers every tenant. Derive it only from
		// authorized rows, including rows outside this page.
		q.Set("source", "1")
		q.Del(modelField)
		if ws == defaultID && d.Defaults[user] != "" {
			q.Set(workspaceField, d.Defaults[user])
		}
	}
	models := []object{}
	known := map[string]bool{}
	rows := []object{}
	more := false
	err = b.pages(ctx, q, func(row object) bool {
		id := text(row["id"])
		if song, ok := row[songField].(object); ok {
			id = text(song["id"])
		}
		if d.Owners[id] != user {
			return true
		}
		mapDefault(row, d.Defaults[user])
		if ws == defaultID && row[workspaceField] != nil && row[workspaceField] != defaultID {
			return true
		}
		if media {
			key, source := historyModel(row)
			if !wantSource {
				delete(row, "source")
			}
			if key != "" && !known[key] {
				known[key] = true
				source["key"] = key
				models = append(models, source)
			}
			if model != "" && key != model {
				return true
			}
		}
		if offset > 0 {
			offset--
			return true
		}
		if len(rows) == 20 {
			more = true
			return media
		}
		rows = append(rows, row)
		return true
	})
	out := object{sessionsPath: rows, moreField: more}
	if media {
		out["models"] = models
	}
	return out, err
}

const nameField = "name"

func historyModel(row object) (string, object) {
	if source, ok := row["source"].(object); ok {
		for _, field := range []string{"audiocpp", "api_model", modelField} {
			if key := text(source[field]); key != "" {
				return key, maps.Clone(source)
			}
		}
	}
	return text(row[modelField]), object{nameField: row["model_name"]}
}

// Saved prompts belong to the user, never to ACE's global document.
func (b *Backend) prompts(user string, body object) (object, error) {
	path := filepath.Join(b.dir, promptsPath, user+".json")
	rows := []object{}
	data, err := os.ReadFile(path)
	if err == nil {
		if err = json.Unmarshal(data, &rows); err != nil {
			return nil, err
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	if body == nil {
		return object{promptsPath: rows}, nil
	}
	clean := func(key string) string { return strings.TrimSpace(text(body[key])) }
	fields := []string{nameField, "caption", lyricsField, "language", "style"}
	var result object
	switch text(body["action"]) {
	case "save":
		if clean("caption") == "" {
			return nil, upstreamError(400)
		}
		for _, row := range rows {
			if row["caption"] == clean("caption") && row[lyricsField] == clean(lyricsField) {
				return row, nil
			}
		}
		result = object{"id": "m" + newID()[:6], createdField: float64(time.Now().UnixMilli()) / 1000}
		for _, k := range fields {
			result[k] = clean(k)
		}
		if result[nameField] == "" {
			words := strings.Fields(clean("caption"))
			name := []rune(strings.Join(words[:min(8, len(words))], " "))
			result[nameField] = string(name[:min(60, len(name))])
		}
		rows = append([]object{result}, rows...)
	case "update", "delete":
		for i, row := range rows {
			if row["id"] != text(body["id"]) {
				continue
			}
			result = row
			if body["action"] == "delete" {
				rows = append(rows[:i], rows[i+1:]...)
			} else {
				for _, k := range fields {
					if _, ok := body[k]; ok {
						result[k] = clean(k)
					}
				}
			}
			break
		}
		if result == nil {
			return nil, upstreamError(404)
		}
	default:
		return nil, upstreamError(400)
	}
	return result, save(path, rows)
}
