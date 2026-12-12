// Package ini reads a small INI dialect: sections, key = value pairs, comments and quoted values.
//
// A file is read into sections in the order they appear. Keys before the first section belong to the
// unnamed section "". A value may be quoted with double quotes, in which case \" and \\ are its only escapes
// and a trailing comment is not stripped from inside the quotes. Duplicate keys in a section are an error,
// so a typo cannot silently override an earlier line.
package ini

import (
	"bufio"
	"fmt"
	"io"
	"sort"
	"strconv"
	"strings"
)

// File is a parsed INI file.
type File struct {
	order    []string
	sections map[string]*Section
}

// Section holds the keys of one section, in file order.
type Section struct {
	Name   string
	keys   []string
	values map[string]string
	lines  map[string]int
}

// ParseError points at the line that could not be read.
type ParseError struct {
	Line int
	Msg  string
}

func (e *ParseError) Error() string {
	return fmt.Sprintf("ini: line %d: %s", e.Line, e.Msg)
}

// Parse reads an INI file from r.
func Parse(r io.Reader) (*File, error) {
	f := &File{sections: map[string]*Section{}}
	current := f.section("")
	scanner := bufio.NewScanner(r)
	n := 0
	for scanner.Scan() {
		n++
		line := strings.TrimSpace(scanner.Text())
		if line == "" || line[0] == ';' || line[0] == '#' {
			continue
		}
		if line[0] == '[' {
			end := strings.IndexByte(line, ']')
			if end < 0 {
				return nil, &ParseError{n, "unclosed section header"}
			}
			name := strings.TrimSpace(line[1:end])
			if name == "" {
				return nil, &ParseError{n, "empty section name"}
			}
			if rest := strings.TrimSpace(line[end+1:]); rest != "" && rest[0] != ';' && rest[0] != '#' {
				return nil, &ParseError{n, "text after section header"}
			}
			current = f.section(name)
			continue
		}
		eq := strings.IndexByte(line, '=')
		if eq <= 0 {
			return nil, &ParseError{n, "expected key = value"}
		}
		key := strings.ToLower(strings.TrimSpace(line[:eq]))
		value, err := parseValue(strings.TrimSpace(line[eq+1:]))
		if err != nil {
			return nil, &ParseError{n, err.Error()}
		}
		if first, dup := current.lines[key]; dup {
			return nil, &ParseError{n, fmt.Sprintf("key %q already set on line %d", key, first)}
		}
		current.keys = append(current.keys, key)
		current.values[key] = value
		current.lines[key] = n
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	return f, nil
}

func (f *File) section(name string) *Section {
	if s, ok := f.sections[name]; ok {
		return s
	}
	s := &Section{Name: name, values: map[string]string{}, lines: map[string]int{}}
	f.sections[name] = s
	f.order = append(f.order, name)
	return s
}

func parseValue(raw string) (string, error) {
	if raw == "" || raw[0] != '"' {
		if i := strings.IndexAny(raw, ";#"); i >= 0 {
			raw = raw[:i]
		}
		return strings.TrimSpace(raw), nil
	}
	var b strings.Builder
	for i := 1; i < len(raw); i++ {
		c := raw[i]
		switch {
		case c == '\\' && i+1 < len(raw) && (raw[i+1] == '"' || raw[i+1] == '\\'):
			b.WriteByte(raw[i+1])
			i++
		case c == '"':
			rest := strings.TrimSpace(raw[i+1:])
			if rest != "" && rest[0] != ';' && rest[0] != '#' {
				return "", fmt.Errorf("text after closing quote")
			}
			return b.String(), nil
		default:
			b.WriteByte(c)
		}
	}
	return "", fmt.Errorf("unclosed quote")
}

// Sections returns the section names in file order, the unnamed section first.
func (f *File) Sections() []string {
	return append([]string(nil), f.order...)
}

// Get returns the value of key in section, and whether it was set.
func (f *File) Get(section, key string) (string, bool) {
	s, ok := f.sections[section]
	if !ok {
		return "", false
	}
	v, ok := s.values[strings.ToLower(key)]
	return v, ok
}

// Int returns the value of key as an integer, or def when it is not set.
func (f *File) Int(section, key string, def int) (int, error) {
	v, ok := f.Get(section, key)
	if !ok {
		return def, nil
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return 0, fmt.Errorf("ini: [%s] %s: %q is not an integer", section, key, v)
	}
	return n, nil
}

// Bool returns the value of key as a boolean (true/false, yes/no, on/off, 1/0), or def when it is not set.
func (f *File) Bool(section, key string, def bool) (bool, error) {
	v, ok := f.Get(section, key)
	if !ok {
		return def, nil
	}
	switch strings.ToLower(v) {
	case "true", "yes", "on", "1":
		return true, nil
	case "false", "no", "off", "0":
		return false, nil
	}
	return false, fmt.Errorf("ini: [%s] %s: %q is not a boolean", section, key, v)
}

// Keys returns the keys of section in file order.
func (f *File) Keys(section string) []string {
	s, ok := f.sections[section]
	if !ok {
		return nil
	}
	return append([]string(nil), s.keys...)
}

// Dump writes the file back in a canonical form: sections sorted by name, keys in file order, values quoted.
func (f *File) Dump(w io.Writer) error {
	names := f.Sections()
	sort.Strings(names)
	for _, name := range names {
		s := f.sections[name]
		if name != "" {
			if _, err := fmt.Fprintf(w, "[%s]\n", name); err != nil {
				return err
			}
		}
		for _, k := range s.keys {
			if _, err := fmt.Fprintf(w, "%s = %s\n", k, strconv.Quote(s.values[k])); err != nil {
				return err
			}
		}
	}
	return nil
}
