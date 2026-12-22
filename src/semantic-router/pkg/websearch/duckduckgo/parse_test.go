package duckduckgo

import "testing"

func nopLogf(string, ...any) {}

// Issue #9654: DuckDuckGo bolds every query term, so a snippet often has
// plain text between <b> runs. snippetPattern used to require consecutive
// tag pairs, so the snippet fell through to snippetAltPattern and stopped
// at the first '<'.
func TestParseResultsKeepsSnippetTextBetweenBoldRuns(t *testing.T) {
	page := `<a class="result__a" href="https://a.example">A</a>` +
		`<a class="result__snippet">In <b>Go</b>, the &quot;<b>regexp</b>&quot; package</a>`

	got := parseResults(page, 10, nopLogf)
	if len(got) != 1 {
		t.Fatalf("results = %+v, want 1 entry", got)
	}
	want := `In Go, the "regexp" package`
	if got[0].Snippet != want {
		t.Fatalf("snippet = %q, want %q", got[0].Snippet, want)
	}
}

// Issue #9654: replacing each tag with a space inserted gaps next to
// punctuation, e.g. "<b>regexp</b>.Compile" -> "regexp .Compile".
// A single bold run still matches snippetPattern today, so this case
// isolates the tag-stripping defect from the snippet-matching defect.
func TestParseResultsDoesNotInsertSpacesAroundInlineBold(t *testing.T) {
	page := `<a class="result__a" href="https://a.example">A</a>` +
		`<a class="result__snippet">See <b>regexp</b>.Compile and (<b>regexp</b>)</a>`

	got := parseResults(page, 10, nopLogf)
	if len(got) != 1 {
		t.Fatalf("results = %+v, want 1 entry", got)
	}
	want := "See regexp.Compile and (regexp)"
	if got[0].Snippet != want {
		t.Fatalf("snippet = %q, want %q", got[0].Snippet, want)
	}
}

func TestParseResultsStripsBoldAdjacentToPunctuation(t *testing.T) {
	page := `<a class="result__a" href="https://a.example">A</a>` +
		`<a class="result__snippet">See <b>regexp</b>.Compile</a>` +
		`<a class="result__a" href="https://b.example">B</a>` +
		`<a class="result__snippet">Call (<b>regexp</b>)</a>`

	got := parseResults(page, 10, nopLogf)
	if len(got) != 2 {
		t.Fatalf("results = %+v, want 2 entries", got)
	}
	if got[0].Snippet != "See regexp.Compile" {
		t.Fatalf("snippet 0 = %q, want %q", got[0].Snippet, "See regexp.Compile")
	}
	if got[1].Snippet != "Call (regexp)" {
		t.Fatalf("snippet 1 = %q, want %q", got[1].Snippet, "Call (regexp)")
	}
}

func TestParseResultsKeepsSpacesAroundBoldWords(t *testing.T) {
	page := `<a class="result__a" href="https://a.example">A</a>` +
		`<a class="result__snippet">An Envoy ExtProc router for <b>LLM</b> inference.</a>`

	got := parseResults(page, 10, nopLogf)
	if len(got) != 1 {
		t.Fatalf("results = %+v, want 1 entry", got)
	}
	want := "An Envoy ExtProc router for LLM inference."
	if got[0].Snippet != want {
		t.Fatalf("snippet = %q, want %q", got[0].Snippet, want)
	}
}

func TestCleanHTMLTagsKeepsBlockLevelSpacing(t *testing.T) {
	got := cleanHTMLTags("first<br>second<p>third</p>")
	want := "first second third"
	if got != want {
		t.Fatalf("cleanHTMLTags = %q, want %q", got, want)
	}
}

// parseSimpleResults runs when the primary link pattern finds nothing.
// snippetFallbackPattern used ([^<]+), which also stopped at the first tag.
func TestParseSimpleResultsKeepsSnippetTextBetweenBoldRuns(t *testing.T) {
	page := `<div class="result__body">` +
		`<a href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example" class="result__a">A</a>` +
		`<a class="result__snippet">In <b>Go</b>, the &quot;<b>regexp</b>&quot; package</a>` +
		`</div>`

	got := parseResults(page, 10, nopLogf)
	if len(got) != 1 {
		t.Fatalf("results = %+v, want 1 entry", got)
	}
	want := `In Go, the "regexp" package`
	if got[0].Snippet != want {
		t.Fatalf("snippet = %q, want %q", got[0].Snippet, want)
	}
}
