package acemusic

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
)

var (
	legacySessionID    = regexp.MustCompile(`^[0-9a-f]{32}$`)
	legacyCollectionID = regexp.MustCompile(`^[0-9a-f]{12}$`)
	snapshotTemp       = regexp.MustCompile(`^\.save-[0-9]+$`)
)

// Keep the marker with ACE's songs so loss of the console directory cannot
// turn a shared library back into a personal one. Return it only if missing.
func (b *Backend) prepareLegacy(d *database, hasIndex bool) (string, error) {
	dir := b.cfg.LegacyDir
	for _, path := range []string{filepath.Dir(dir), dir} {
		info, err := os.Lstat(path)
		if errors.Is(err, os.ErrNotExist) {
			if err := os.MkdirAll(dir, 0700); err != nil {
				return "", err
			}
			break
		}
		if err != nil {
			return "", err
		}
		if !info.IsDir() {
			return "", fmt.Errorf("expected a directory at %s", path)
		}
	}
	marker := filepath.Join(dir, ".acemusic-shared")
	info, err := os.Lstat(marker)
	if err == nil {
		if !info.Mode().IsRegular() || !hasIndex {
			return "", errors.New("invalid shared music state: restore the ownership snapshot and library together")
		}
		return "", nil
	}
	if !errors.Is(err, os.ErrNotExist) {
		return "", err
	}
	if !hasIndex {
		if err := b.importLegacy(d); err != nil {
			return "", err
		}
	}
	return marker, nil
}

// The daemon may still be starting during import. Move the owner's old default
// songs via ACE on first library access. Retries only see songs still there.
func (b *Backend) moveLegacyDefault(ctx context.Context, user string) error {
	unlock := b.lockUser(user)
	defer unlock()
	if b.snapshot().PendingDefaultOwner != user {
		return nil
	}
	ws, err := b.defaultWorkspace(ctx, user)
	if err != nil {
		return err
	}
	if err := b.moveSongs(ctx, user, defaultID, ws); err != nil {
		return err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	d := b.state.clone()
	d.PendingDefaultOwner = ""
	return b.commitLocked(d)
}

// importLegacy seeds only a new ownership snapshot.
func (b *Backend) importLegacy(d *database) error {
	owner, dir := b.cfg.LegacyOwner, b.cfg.LegacyDir
	if !userPattern.MatchString(owner) {
		return errors.New("invalid ACEMUSIC_LEGACY_OWNER")
	}
	// A missing snapshot alongside other console state may be a damaged
	// shared installation. Never assign its sessions to a single user.
	files, err := os.ReadDir(b.dir)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	for _, file := range files {
		// save may have been interrupted before renaming the first snapshot.
		if !file.Type().IsRegular() || !snapshotTemp.MatchString(file.Name()) {
			return errors.New("missing ownership snapshot in existing music state")
		}
	}

	if err := d.importCollections(dir, owner); err != nil {
		return err
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	for _, entry := range entries {
		id := entry.Name()
		if !legacySessionID.MatchString(id) {
			continue
		}
		if !entry.IsDir() {
			return fmt.Errorf("invalid session directory %s", id)
		}
		var session struct {
			ID     string
			Order  *uint64
			Status string
		}
		if ok, err := readLegacyJSON(filepath.Join(dir, id, "session.json"), &session); err != nil {
			return err
		} else if !ok {
			continue // ACE ignores leftover files after session deletion.
		}
		if session.ID != id || session.Order == nil || session.Status == "" {
			return fmt.Errorf("invalid session %s", id)
		}
		var song struct{ Workspace string }
		if _, err := readLegacyJSON(filepath.Join(dir, id, "song.json"), &song); err != nil {
			return err
		}
		if ws := song.Workspace; ws == "" || ws == defaultID {
			d.PendingDefaultOwner = owner
		} else if d.Workspaces[ws] != owner {
			return fmt.Errorf("unknown workspace for session %s", id)
		}
		d.Owners[id] = owner
	}
	return nil
}

func (d database) importCollections(dir, owner string) error {
	var library struct {
		Workspaces, Playlists []struct{ ID string }
	}
	ok, err := readLegacyJSON(filepath.Join(dir, "library.json"), &library)
	if err != nil || !ok {
		return err // A default-only library can have no document.
	}
	if library.Workspaces == nil || library.Playlists == nil {
		return errors.New("invalid personal library")
	}
	for _, ws := range library.Workspaces {
		if ws.ID == defaultID {
			continue // The daemon's default must never become a private write target.
		}
		if !legacyCollectionID.MatchString(ws.ID) || d.Workspaces[ws.ID] != "" {
			return errors.New("invalid personal workspace")
		}
		d.Workspaces[ws.ID] = owner
	}
	for _, pl := range library.Playlists {
		if !legacyCollectionID.MatchString(pl.ID) || d.Playlists[pl.ID] != "" {
			return errors.New("invalid personal playlist")
		}
		d.Playlists[pl.ID] = owner
	}
	return nil
}

func readLegacyJSON(path string, dst any) (bool, error) {
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if !info.Mode().IsRegular() {
		return false, fmt.Errorf("expected a regular file at %s", path)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return false, err
	}
	if err := json.Unmarshal(data, dst); err != nil {
		return false, fmt.Errorf("read %s: %w", path, err)
	}
	return true, nil
}
