package acemusic

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"time"
)

type phase string

const (
	queued      phase = "queued"
	writing     phase = "writing"
	prepared    phase = "prepared"
	dispatching phase = "dispatching"
	running     phase = "running"
	stopping    phase = "stopping"
	completed   phase = "completed"
	canceled    phase = "canceled"
	failed      phase = "failed"
)

// Before audio submission, persist a phase that older versions can safely
// interrupt on rollback. The saved song distinguishes a resumable draft.
func (p phase) MarshalText() ([]byte, error) {
	if p == writing || p == prepared {
		p = queued
	}
	return []byte(p), nil
}

type job struct {
	ID, User, Session, Format string
	Phase                     phase
	Song                      *songText `json:",omitempty"`
	Input                     *request  `json:",omitempty"`
	Created                   time.Time
	Settled                   *time.Time `json:",omitempty"`
	Seconds                   float64    `json:",omitempty"`
	Code                      string     `json:",omitempty"`
	Cancel, Deleted           bool
}

func (j job) terminal() bool { return j.Settled != nil }

func (j *job) finish(p phase, code string) {
	if p != completed {
		j.Song = nil
	}
	now := time.Now().UTC()
	j.Phase, j.Code, j.Settled, j.Input = p, code, &now, nil
}

type receipt struct {
	ID, Fingerprint string
	Created         time.Time
}
type artifact struct{ User, Session, Format string }

const archiveTTL = time.Hour // ACE removes generated ZIPs after one hour.

type archiveReceipt struct {
	User    string
	Expires time.Time
}

func (a *archiveReceipt) UnmarshalJSON(data []byte) error {
	// Older snapshots stored the owner alone. Give these links at most
	// one more lifetime. ACE still enforces the original file expiry.
	if len(data) > 0 && data[0] == '"' {
		a.Expires = time.Now().UTC().Add(archiveTTL)
		return json.Unmarshal(data, &a.User)
	}
	type entry archiveReceipt
	return json.Unmarshal(data, (*entry)(a))
}

// A single atomic snapshot commits receipts, status and ownership together.
// Snapshots contain metadata only. Completed files remain owned by ACE.
type database struct {
	Version                                 int
	Jobs                                    map[string]job
	Keys                                    map[string]receipt
	Downloads                               map[string]artifact
	Owners, Defaults, Workspaces, Playlists map[string]string
	PendingDefaultOwner                     string `json:",omitempty"`
	Archives                                map[string]archiveReceipt
	PendingDeletes                          map[string]string
	// Persist an upper bound on outstanding detached web calls across a
	// console-only restart. ACE's busy flag excludes these operations.
	Cooldown time.Time
}

func newDB() database {
	return database{
		Version: 1,
		Jobs:    map[string]job{}, Keys: map[string]receipt{}, Downloads: map[string]artifact{},
		Owners: map[string]string{}, Defaults: map[string]string{}, Workspaces: map[string]string{},
		Playlists: map[string]string{}, Archives: map[string]archiveReceipt{}, PendingDeletes: map[string]string{},
	}
}

func (d database) clone() database {
	d.Jobs = maps.Clone(d.Jobs)
	d.Keys = maps.Clone(d.Keys)
	d.Downloads = maps.Clone(d.Downloads)
	d.Owners = maps.Clone(d.Owners)
	d.Defaults = maps.Clone(d.Defaults)
	d.Workspaces = maps.Clone(d.Workspaces)
	d.Playlists = maps.Clone(d.Playlists)
	d.Archives = maps.Clone(d.Archives)
	d.PendingDeletes = maps.Clone(d.PendingDeletes)
	return d
}

func newID() string {
	var id [16]byte
	if _, err := rand.Read(id[:]); err != nil {
		panic(err)
	}
	return hex.EncodeToString(id[:])
}

func save(path string, value any) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".save-*")
	if err != nil {
		return err
	}
	defer func() { _ = os.Remove(f.Name()) }()
	if err = json.NewEncoder(f).Encode(value); err == nil {
		err = f.Sync()
	}
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	if err = os.Rename(f.Name(), path); err != nil {
		return err
	}
	dir, err := os.Open(filepath.Dir(path))
	if err == nil {
		_ = dir.Sync()
		_ = dir.Close()
	}
	return nil
}

// commitLocked publishes a new snapshot only once it is durable.
func (b *Backend) commitLocked(d database) error {
	if err := save(filepath.Join(b.dir, "library.json"), d); err != nil {
		return fmt.Errorf("persist music state: %w", err)
	}
	b.state = d
	return nil
}

func (b *Backend) open() error {
	d := newDB()
	data, err := os.ReadFile(filepath.Join(b.dir, "library.json"))
	hasIndex := err == nil
	if hasIndex {
		d = database{}
		if err = json.Unmarshal(data, &d); err != nil {
			return err
		}
		if d.Version != 1 || d.Jobs == nil || d.Owners == nil || d.Keys == nil || d.Downloads == nil || d.Workspaces == nil || d.Defaults == nil || d.Playlists == nil || d.Archives == nil || d.PendingDeletes == nil {
			return errors.New("invalid music state")
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	var marker string
	if b.cfg.LegacyDir != "" {
		marker, err = b.prepareLegacy(&d, hasIndex)
		if err != nil {
			return fmt.Errorf("prepare music library: %w", err)
		}
	}
	if err := os.MkdirAll(b.dir, 0700); err != nil {
		return err
	}
	for id, j := range d.Jobs {
		if j.Deleted {
			// Scrub text retained by earlier snapshots after library deletion.
			j.Song = nil
		}
		switch j.Phase {
		case queued, writing, prepared:
			switch {
			case j.Cancel:
				j.finish(canceled, "")
			case j.Song != nil && j.Input != nil:
				j.Phase = prepared
			default:
				j.finish(failed, interrupted)
			}
		case dispatching:
			j.finish(failed, submissionUnknown)
		}
		d.Jobs[id] = j
	}
	now := time.Now().UTC()
	// An outstanding call has an unknown outcome after a console restart.
	if limit := now.Add(gpuCooldown); d.Cooldown.After(limit) {
		d.Cooldown = limit
	}
	b.uncertainUntil = d.Cooldown
	b.prune(&d, now)
	if err := b.commitLocked(d); err != nil {
		return err
	}
	// Never mark an interrupted initial import as shared. A restart between
	// these writes will see the snapshot and finish marking it before serving.
	if marker != "" {
		if err := save(marker, true); err != nil {
			return fmt.Errorf("mark shared music library: %w", err)
		}
	}
	return os.MkdirAll(filepath.Join(b.dir, promptsPath), 0700)
}

func (b *Backend) prune(d *database, now time.Time) {
	for name, a := range d.Archives {
		if !now.Before(a.Expires) {
			delete(d.Archives, name)
		}
	}
	pinned := map[string]bool{}
	for k, r := range d.Keys {
		if now.Sub(r.Created) >= b.cfg.IdempotencyTTL {
			delete(d.Keys, k)
		} else {
			pinned[r.ID] = true
		}
	}
	for id, j := range d.Jobs {
		if j.terminal() && d.PendingDeletes[j.Session] == "" && !pinned[id] && now.Sub(*j.Settled) >= max(7*24*time.Hour, b.cfg.IdempotencyTTL) {
			delete(d.Jobs, id)
		}
	}
}

func (b *Backend) snapshot() database {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.state
}

func (d database) active(session string) bool {
	for _, j := range d.Jobs {
		if j.Session == session && !j.terminal() {
			return true
		}
	}
	return false
}

func (d database) queue() (job, job, int) {
	var head, active job
	n := 0
	for _, j := range d.Jobs {
		if j.terminal() {
			continue
		}
		if j.Phase != queued && j.Phase != prepared {
			active = j
			continue
		}
		if head.ID == "" || j.Created.Before(head.Created) {
			head = j
		}
		n++
	}
	return head, active, n
}
