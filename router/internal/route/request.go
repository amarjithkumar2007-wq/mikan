package route

import "strings"

// truthy is Python truthiness for a decoded JSON value.
func truthy(v any) bool {
	switch x := v.(type) {
	case nil:
		return false
	case bool:
		return x
	case float64:
		return x != 0
	case string:
		return x != ""
	case []any:
		return len(x) > 0
	case map[string]any:
		return len(x) > 0
	}
	return true
}

// isOne is Python's `v == 1` for a decoded JSON value (True == 1 in Python).
func isOne(v any) bool {
	switch x := v.(type) {
	case float64:
		return x == 1
	case bool:
		return x
	}
	return false
}

// BypassReason mirrors mikan.route.rule.bypass_reason: why a chat request cannot go to the student, or "".
func BypassReason(req map[string]any) string {
	if truthy(req["tools"]) || truthy(req["functions"]) {
		return "tools"
	}
	if tc, ok := req["tool_choice"]; ok && tc != nil && tc != "none" {
		return "tools"
	}
	if n, ok := req["n"]; ok && n != nil && !isOne(n) {
		return "n"
	}
	msgs, ok := req["messages"].([]any)
	if !ok || len(msgs) == 0 {
		return "no_messages"
	}
	last, ok := msgs[len(msgs)-1].(map[string]any)
	if !ok || last["role"] != "user" {
		return "last_message_not_user"
	}
	if _, ok := MessageText(last["content"]); !ok {
		return "non_text_input"
	}
	return ""
}

// MessageText mirrors mikan.route.rule.message_text: a string, or the text parts of a content list joined.
func MessageText(content any) (string, bool) {
	switch c := content.(type) {
	case string:
		return c, true
	case []any:
		var b strings.Builder
		n := 0
		for _, p := range c {
			part, ok := p.(map[string]any)
			if !ok {
				continue
			}
			switch part["type"] {
			case "text", "input_text", "output_text":
			default:
				continue
			}
			n++
			text, present := part["text"]
			if !present {
				continue // Python: p.get("text", "")
			}
			s, ok := text.(string)
			if !ok {
				return "", false
			}
			b.WriteString(s)
		}
		if n > 0 {
			return b.String(), true
		}
	}
	return "", false
}

// StudentInput mirrors mikan.route.rule.student_input: the last user message without the wrapper lines training
// stripped, then stripped of surrounding whitespace. Call it only when BypassReason is "".
func StudentInput(req map[string]any, prefix, suffix string) string {
	msgs := req["messages"].([]any)
	text, _ := MessageText(msgs[len(msgs)-1].(map[string]any)["content"])
	if prefix != "" && strings.HasPrefix(text, prefix) {
		text = text[len(prefix):]
	}
	if suffix != "" && strings.HasSuffix(text, suffix) {
		text = text[:len(text)-len(suffix)]
	}
	return PyStrip(text)
}
