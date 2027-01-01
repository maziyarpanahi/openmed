package com.openmed.openmedkit.evidence

import java.math.BigInteger
import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/**
 * A JSON value read the way Python's strict contract loaders read it.
 *
 * Integers stay exact and distinct from other numbers, so a float anywhere in
 * a contract record can be refused as Python's `strict_json_object()` refuses
 * it. [canonical] writes the RFC 8785 form of a value without floats, which for
 * the ASCII grammars of the contract records equals Python's sorted, compact
 * `json.dumps()`.
 */
internal sealed class StrictJson {
    object Null : StrictJson()

    data class Bool(val value: Boolean) : StrictJson()

    data class Integer(val value: BigInteger) : StrictJson()

    /** A number with a fraction or an exponent; [lexeme] is never written. */
    data class Decimal(val lexeme: String) : StrictJson()

    data class Str(val value: String) : StrictJson()

    data class Arr(val items: List<StrictJson>) : StrictJson()

    /** Members in document order; a strict parse never has duplicates. */
    data class Obj(val members: Map<String, StrictJson>) : StrictJson()

    /** Whether a [Decimal] appears anywhere in this value. */
    val containsDecimal: Boolean
        get() = when (this) {
            is Decimal -> true
            is Arr -> items.any { it.containsDecimal }
            is Obj -> members.values.any { it.containsDecimal }
            else -> false
        }

    /** The integer as an [Int], or `null` when it is not an integer in range. */
    val intValue: Int?
        get() = (this as? Integer)?.value?.takeIf { it.bitLength() < 32 }?.toInt()

    /** The integer as a [Long], or `null` when it is not an integer in range. */
    val longValue: Long?
        get() = (this as? Integer)?.value?.takeIf { it.bitLength() < 64 }?.toLong()

    /** The string, or `null` for any other value. */
    val stringValue: String?
        get() = (this as? Str)?.value

    /** RFC 8785 canonical JSON: members sorted, no whitespace, no floats. */
    fun canonical(): String = StringBuilder().also { write(it, this) }.toString()

    /** The equivalent kotlinx JSON element. */
    fun toJsonElement(): JsonElement = when (this) {
        Null -> JsonNull
        is Bool -> JsonPrimitive(value)
        is Integer -> JsonPrimitive(value)
        is Decimal -> JsonPrimitive(lexeme.toBigDecimal())
        is Str -> JsonPrimitive(value)
        is Arr -> JsonArray(items.map { it.toJsonElement() })
        is Obj -> JsonObject(members.mapValues { it.value.toJsonElement() })
    }

    companion object {
        /** The deepest nesting a strict parse accepts. */
        const val MAX_DEPTH: Int = 64

        private val integerLexeme = Regex("-?(0|[1-9][0-9]*)")

        /**
         * Parses one JSON document, or returns `null` for invalid JSON, a
         * duplicate member, a `NaN` or `Infinity` constant, a byte order mark or
         * nesting deeper than [MAX_DEPTH].
         */
        fun parse(text: String): StrictJson? = try {
            Parser(text).document()
        } catch (_: Invalid) {
            null
        }

        /** Decodes strict UTF-8 and parses it like the [String] overload. */
        fun parse(bytes: ByteArray): StrictJson? {
            val text = try {
                Charsets.UTF_8.newDecoder()
                    .onMalformedInput(CodingErrorAction.REPORT)
                    .onUnmappableCharacter(CodingErrorAction.REPORT)
                    .decode(ByteBuffer.wrap(bytes))
                    .toString()
            } catch (_: CharacterCodingException) {
                return null
            }
            return parse(text)
        }

        /** Converts a kotlinx element; numbers keep their integer or decimal form. */
        fun from(element: JsonElement): StrictJson = when (element) {
            is JsonNull -> Null
            is JsonObject -> Obj(element.mapValues { from(it.value) })
            is JsonArray -> Arr(element.map { from(it) })
            is JsonPrimitive -> when {
                element.isString -> Str(element.content)
                element.content == "true" -> Bool(true)
                element.content == "false" -> Bool(false)
                integerLexeme.matches(element.content) -> Integer(BigInteger(element.content))
                else -> Decimal(element.content)
            }
        }

        private fun write(out: StringBuilder, value: StrictJson) {
            when (value) {
                Null -> out.append("null")
                is Bool -> out.append(value.value)
                is Integer -> out.append(value.value.toString())
                is Decimal -> throw IllegalArgumentException("canonical JSON has no floats")
                is Str -> quote(out, value.value)
                is Arr -> {
                    out.append('[')
                    value.items.forEachIndexed { index, item ->
                        if (index > 0) out.append(',')
                        write(out, item)
                    }
                    out.append(']')
                }
                is Obj -> {
                    out.append('{')
                    // RFC 8785 orders members by UTF-16 code units.
                    value.members.keys.sorted().forEachIndexed { index, key ->
                        if (index > 0) out.append(',')
                        quote(out, key)
                        out.append(':')
                        write(out, value.members.getValue(key))
                    }
                    out.append('}')
                }
            }
        }

        private fun quote(out: StringBuilder, value: String) {
            out.append('"')
            for (character in value) {
                when (character) {
                    '"' -> out.append("\\\"")
                    '\\' -> out.append("\\\\")
                    '\b' -> out.append("\\b")
                    '\u000C' -> out.append("\\f")
                    '\n' -> out.append("\\n")
                    '\r' -> out.append("\\r")
                    '\t' -> out.append("\\t")
                    else -> if (character.code < 0x20) {
                        out.append("\\u").append(character.code.toString(16).padStart(4, '0'))
                    } else {
                        out.append(character)
                    }
                }
            }
            out.append('"')
        }
    }

    private class Invalid : Exception() {
        override fun fillInStackTrace(): Throwable = this
    }

    private class Parser(private val text: String) {
        private var index = 0

        fun document(): StrictJson {
            skipWhitespace()
            val value = value(depth = 1)
            skipWhitespace()
            if (index != text.length) throw Invalid()
            return value
        }

        private fun value(depth: Int): StrictJson {
            if (depth > MAX_DEPTH) throw Invalid()
            return when (peek()) {
                '{' -> obj(depth)
                '[' -> arr(depth)
                '"' -> Str(string())
                't' -> literal("true", Bool(true))
                'f' -> literal("false", Bool(false))
                'n' -> literal("null", Null)
                else -> number()
            }
        }

        private fun obj(depth: Int): StrictJson {
            index += 1
            val members = LinkedHashMap<String, StrictJson>()
            skipWhitespace()
            if (peek() == '}') {
                index += 1
                return Obj(members)
            }
            while (true) {
                skipWhitespace()
                if (peek() != '"') throw Invalid()
                val key = string()
                skipWhitespace()
                expect(':')
                skipWhitespace()
                if (members.put(key, value(depth + 1)) != null) throw Invalid()
                skipWhitespace()
                when (peek()) {
                    ',' -> index += 1
                    '}' -> {
                        index += 1
                        return Obj(members)
                    }
                    else -> throw Invalid()
                }
            }
        }

        private fun arr(depth: Int): StrictJson {
            index += 1
            val items = mutableListOf<StrictJson>()
            skipWhitespace()
            if (peek() == ']') {
                index += 1
                return Arr(items)
            }
            while (true) {
                skipWhitespace()
                items += value(depth + 1)
                skipWhitespace()
                when (peek()) {
                    ',' -> index += 1
                    ']' -> {
                        index += 1
                        return Arr(items)
                    }
                    else -> throw Invalid()
                }
            }
        }

        private fun string(): String {
            index += 1
            val builder = StringBuilder()
            while (true) {
                val character = text.getOrNull(index) ?: throw Invalid()
                index += 1
                when {
                    character == '"' -> return builder.toString()
                    character == '\\' -> builder.append(escape())
                    character.code < 0x20 -> throw Invalid()
                    else -> builder.append(character)
                }
            }
        }

        private fun escape(): Char {
            val escape = text.getOrNull(index) ?: throw Invalid()
            index += 1
            return when (escape) {
                '"' -> '"'
                '\\' -> '\\'
                '/' -> '/'
                'b' -> '\b'
                'f' -> '\u000C'
                'n' -> '\n'
                'r' -> '\r'
                't' -> '\t'
                'u' -> {
                    if (index + 4 > text.length) throw Invalid()
                    val hex = text.substring(index, index + 4)
                    if (!hex.all { it in '0'..'9' || it in 'a'..'f' || it in 'A'..'F' }) throw Invalid()
                    index += 4
                    hex.toInt(16).toChar()
                }
                else -> throw Invalid()
            }
        }

        private fun number(): StrictJson {
            val start = index
            if (peek() == '-') index += 1
            when {
                peek() == '0' -> index += 1
                peek()?.let { it in '1'..'9' } == true -> skipDigits()
                else -> throw Invalid()
            }
            var integral = true
            if (peek() == '.') {
                integral = false
                index += 1
                if (peek()?.let { it in '0'..'9' } != true) throw Invalid()
                skipDigits()
            }
            if (peek() == 'e' || peek() == 'E') {
                integral = false
                index += 1
                if (peek() == '+' || peek() == '-') index += 1
                if (peek()?.let { it in '0'..'9' } != true) throw Invalid()
                skipDigits()
            }
            val lexeme = text.substring(start, index)
            return if (integral) Integer(BigInteger(lexeme)) else Decimal(lexeme)
        }

        private fun skipDigits() {
            while (peek()?.let { it in '0'..'9' } == true) index += 1
        }

        private fun literal(word: String, value: StrictJson): StrictJson {
            if (!text.startsWith(word, index)) throw Invalid()
            index += word.length
            return value
        }

        private fun expect(character: Char) {
            if (peek() != character) throw Invalid()
            index += 1
        }

        private fun peek(): Char? = text.getOrNull(index)

        private fun skipWhitespace() {
            while (peek() == ' ' || peek() == '\t' || peek() == '\n' || peek() == '\r') index += 1
        }
    }
}
