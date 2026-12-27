/**
 * Lightweight client-side i18n helper for SkelLift interactive showcases.
 * Pure ESM, zero external dependencies.
 */

const STORAGE_KEY = 'skellift_lang';
const OVERVIEW_EN_URL = './index.html?lang=en';
const OVERVIEW_JA_URL = './index.ja.html?lang=ja';

function normalizeLanguages(languages) {
  if (typeof languages === 'string') return [languages];
  if (Array.isArray(languages)) return languages;
  if (typeof navigator !== 'undefined') {
    if (Array.isArray(navigator.languages) && navigator.languages.length > 0) {
      return navigator.languages;
    }
    if (typeof navigator.language === 'string') {
      return [navigator.language];
    }
  }
  return [];
}

/**
 * Returns true if the primary preferred browser language is Japanese.
 * Intentionally checks the first entry so English-primary users with
 * Japanese as a secondary language receive the English UI.
 */
export function isJapaneseLocale(languages) {
  const list = normalizeLanguages(languages);
  if (list.length === 0) return false;
  const primary = list[0];
  return typeof primary === 'string' && /^ja(?:-|$)/i.test(primary.trim());
}

function getQueryLang(search) {
  const raw = typeof search === 'string'
    ? search
    : (typeof location !== 'undefined' ? location.search : '');
  const q = new URLSearchParams(raw).get('lang');
  return (q === 'ja' || q === 'en') ? q : null;
}

function safeReadSavedLang() {
  try {
    const v = localStorage.getItem(STORAGE_KEY);
    return (v === 'ja' || v === 'en') ? v : null;
  } catch {
    return null;
  }
}

function safeWriteSavedLang(lang) {
  try {
    localStorage.setItem(STORAGE_KEY, lang);
  } catch {
    // Ignore storage errors (private mode, restricted iframes, etc.)
  }
}

/**
 * Resolves the effective language ('en' | 'ja') from:
 * 1) explicit `?lang=ja|en` query param
 * 2) persisted `localStorage('skellift_lang')`
 * 3) primary browser locale
 */
export function resolvePreferredLang({ search, savedLang, languages } = {}) {
  const queryLang = getQueryLang(search);
  if (queryLang) return queryLang;
  if (savedLang === 'ja' || savedLang === 'en') return savedLang;
  return isJapaneseLocale(languages) ? 'ja' : 'en';
}

/**
 * Returns true when a Japanese-only page (index.ja.html / landing.ja.html)
 * should redirect to its English counterpart.
 */
export function shouldRedirectJaPageToEn({ search, savedLang, languages } = {}) {
  const queryLang = getQueryLang(search);
  if (queryLang === 'ja') return false;
  if (queryLang === 'en') return true;
  if (savedLang === 'en') return true;
  if (savedLang === 'ja') return false;
  return !isJapaneseLocale(languages);
}

/**
 * Initializes `EN / 日本語` auto-switching and toggle handling for showcase pages.
 */
export function initShowcaseI18n(dict, { toggleBtnEl = null, onLangChange = null } = {}) {
  const queryLang = getQueryLang();
  if (queryLang) safeWriteSavedLang(queryLang);

  let lang = resolvePreferredLang({
    savedLang: safeReadSavedLang(),
  });

  function t(key, fallback = '') {
    const cur = dict[lang];
    if (cur && Object.prototype.hasOwnProperty.call(cur, key)) return cur[key];
    const en = dict.en;
    if (en && Object.prototype.hasOwnProperty.call(en, key)) return en[key];
    return fallback;
  }

  function apply(nextLang) {
    lang = nextLang === 'ja' ? 'ja' : 'en';
    if (typeof document !== 'undefined') {
      document.documentElement.lang = lang;
      const title = dict[lang]?.__title;
      if (typeof title === 'string') document.title = title;

      document.querySelectorAll('[data-i18n]').forEach((el) => {
        const key = el.getAttribute('data-i18n');
        const val = dict[lang]?.[key];
        if (typeof val === 'string') el.textContent = val;
      });

      document.querySelectorAll('[data-i18n-title]').forEach((el) => {
        const key = el.getAttribute('data-i18n-title');
        const val = dict[lang]?.[key];
        if (typeof val === 'string') el.setAttribute('title', val);
      });

      const overviewLinks = document.querySelectorAll('nav a[data-i18n="nav_overview"]');
      overviewLinks.forEach((a) => {
        a.setAttribute('href', lang === 'ja' ? OVERVIEW_JA_URL : OVERVIEW_EN_URL);
      });
    }

    if (toggleBtnEl) {
      toggleBtnEl.textContent = lang === 'ja' ? 'EN' : '日本語';
      toggleBtnEl.setAttribute('aria-label', lang === 'ja' ? 'Switch to English' : '日本語に切り替え');
    }

    if (typeof onLangChange === 'function') {
      onLangChange(lang, t);
    }
  }

  if (toggleBtnEl) {
    toggleBtnEl.addEventListener('click', () => {
      const next = lang === 'ja' ? 'en' : 'ja';
      safeWriteSavedLang(next);
      apply(next);
    });
  }

  apply(lang);

  return {
    getLang: () => lang,
    setLang: (next) => {
      const normalized = next === 'ja' ? 'ja' : 'en';
      safeWriteSavedLang(normalized);
      apply(normalized);
    },
    t,
  };
}
