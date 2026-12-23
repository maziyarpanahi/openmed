package com.openmed.openmedkit.deid

import java.util.Locale

/**
 * Supported text rewrite strategies for Android de-identification.
 */
enum class DeidentifyMethod {
    MASK,
    REMOVE,
    REPLACE,
    HASH,
}

/** The lowercase method name receipts record, such as `mask`. */
internal val DeidentifyMethod.wireName: String
    get() = name.lowercase(Locale.ROOT)
