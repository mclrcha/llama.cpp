#pragma once

#include "json-schema.h"
#include "json.h"

#include <functional>
#include <optional>
#include <string>

std::string json_schema_to_grammar(const common_json & schema, bool force_gbnf = false);
std::string json_schema_to_grammar(const common_chat_schema_document & schema);

// A start-anchored literal and the number of characters allowed after it.
// The prefix is decoded, so JSON and raw tool parameters can encode it separately.
struct common_schema_prefix {
    std::string text;
    int min_tail = 0;
    int max_tail = -1; // unbounded
};

std::optional<common_schema_prefix> common_schema_literal_prefix(const common_chat_schema_string & schema);

struct common_grammar_builder {
    std::function<std::string(const std::string &, const std::string &)>    add_rule;
    std::function<std::string(const std::string &, const common_chat_schema &)> add_schema;
};

struct common_grammar_options {
    bool dotall = false;
};

std::string gbnf_format_literal(const std::string & literal);
std::string gbnf_format_rule_name(const std::string & name);

std::string build_grammar(const std::function<void(const common_grammar_builder &)> & cb, const common_grammar_options & options = {});
