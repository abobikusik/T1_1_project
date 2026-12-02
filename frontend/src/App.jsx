import { useState, useEffect } from "react";

const API_BASE = "http://localhost:8000/api";

function renderHighlightedText(text, terms) {
  if (!text || !terms || terms.length === 0) return text;
  const cleanTerms = terms.filter(Boolean);
  if (cleanTerms.length === 0) return text;
  const escaped = cleanTerms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const regex = new RegExp(`(?<![a-zа-яё0-9_+#])(${escaped.join("|")})(?![a-zа-яё0-9_+#])`, "gi");

  const nodes = [];
  let lastIndex = 0;
  let match;
  let keyIdx = 0;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }
    nodes.push(
      <mark key={keyIdx++} className="skill-highlight">
        {match[0]}
      </mark>
    );
    lastIndex = match.index + match[0].length;
    if (match[0].length === 0) regex.lastIndex++;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }
  return nodes;
}

const ALGO_DOCS = {
  tfidf: {
    badge: "Скоринг по навыкам",
    title: "TF-IDF по словарю навыков (Term Frequency - Inverse Document Frequency)",
    lead: "Алгоритм отбирает резюме под вакансию на основе взвешенного пересечения навыков. Вместо того чтобы считать все навыки одинаково важными, система оценивает «редкость» и ценность каждого навыка по всей базе загруженных резюме.",
    steps: [
      {
        heading: "Шаг А. Расчёт веса редкости навыка - IDF (Inverse Document Frequency)",
        text: "Для каждого навыка s из словаря вычисляется его инверсная документная частота по выборке из N резюме:",
        formula: "IDF(s) = ln( (N + 1) / (DF(s) + 1) ) + 1",
        bullets: [
          "N - общее количество резюме в анализируемой выборке (например, N = 1000).",
          "DF(s) - количество резюме, в которых встретился навык s (Document Frequency).",
          "+1 (Laplace smoothing) - сглаживание, исключающее деление на ноль при отсутствии навыка в базе.",
          "Частые навыки (Excel, Коммуникабельность) имеют высокое DF(s), поэтому их вес стремится к 1. Редкие навыки (Kubernetes, Hadoop, Basel) получают высокий вес IDF(s)."
        ]
      },
      {
        heading: "Шаг Б. Бинарный учёт частоты - Binary TF",
        text: "Для конкретной вакансии V и кандидата C определяются множества навыков S_V и S_C, а также их пересечение S_match = S_V ∩ S_C:",
        formula: "TF(s, C) = 1, если навык s ∈ S_C;   иначе 0",
        bullets: [
          "Факт наличия навыка в резюме фиксируется строго единицей.",
          "Повторения одного и того же слова в тексте резюме не увеличивают балл - это полностью защищает рейтинг от накрутки и спама ключевыми словами."
        ]
      },
      {
        heading: "Шаг В. Итоговый процент совпадения (TF-IDF Score)",
        text: "Суммарный вес совпавших навыков делится на максимально возможный вес всех требований целевой вакансии:",
        formula: "TF-IDF Score(V, C) = ( ∑_{s ∈ S_match} IDF(s)  /  ∑_{s ∈ S_V} IDF(s) ) × 100%",
        bullets: [
          "Чем более редкие и критичные для рынка навыки вакансии закрывает кандидат, тем выше его итоговый процент."
        ]
      }
    ],
    priorities: [
      {
        rank: "1-й приоритет",
        name: "TF-IDF Score (%)",
        desc: "Кандидат, закрывающий наиболее редкие и ценные требования вакансии по эталонным весам IDF, всегда поднимается выше."
      },
      {
        rank: "2-й приоритет",
        name: "Опыт работы (стаж)",
        desc: "При одинаковом проценте совпадения навыков (tie-break) выше ставится кандидат с большим опытом работы."
      },
      {
        rank: "3-й приоритет",
        name: "|S_match| (число совпадений)",
        desc: "При равенстве процента и стажа приоритет отдаётся кандидату с большим абсолютным количеством совпавших навыков."
      }
    ]
  },
  second: {
    badge: "Полнотекстовый скоринг",
    title: "Скоринг кандидатов на основе трёх равноправных оценок: навыков, текста и опыта (t1-scoring)",
    lead: "Формула мэтчинга отбирает резюме под вакансию на основе трёх равноправных оценок — навыков, текста и опыта. Итоговый скор кандидата — среднее арифметическое трёх оценок: Total(V, C) = (Skills(V, C) + Text(V, C) + Experience(V, C)) / 3. Каждая из трёх оценок считается независимо; веса фиксированы и равны 1/3.",
    steps: [
      {
        heading: "1. Оценка навыков (Skills)",
        text: "Навыки извлекаются из вакансии и резюме по словарю с синонимами (465 навыков: «Python / питон / py», «PostgreSQL / постгрес / psql» и т. д.). Каждый документ представляется бинарным вектором по всему словарю: 1 — навык найден, 0 — нет. Для вакансии V и кандидата C оценка — косинусное сходство бинарных векторов:",
        formula: "Skills(V, C) = cos(s_V, s_C) = (s_V · s_C) / (||s_V|| ||s_C||) = |S_match| / √(|S_V| · |S_C|)",
        bullets: [
          "S_V = {s_1, ..., s_k} — множество навыков вакансии; S_C — множество навыков кандидата; S_match = S_V ∩ S_C — совпавшие навыки.",
          "s_V, s_C — бинарные векторы признаков «навык найден».",
          "Бинарный учёт исключает завышение балла за счёт спама: навык, повторённый десять раз, весит столько же, сколько упомянутый один раз."
        ]
      },
      {
        heading: "2. Оценка текста (Text) — смысловые блоки и TF-IDF",
        text: "Весь текст вакансии и резюме сравнивается целиком через TF-IDF и косинусное сходство со взвешиванием смысловых блоков (требования и опыт — вес 1.5, «о компании» и «условия» — 0.2–0.3, персональные данные — ×0):",
        formula: "TF-IDF(t, d) = (1 + ln tf(t, d)) · (ln((N + 1) / (df(t) + 1)) + 1)   |   Text(V, C) = 0.7 · cos_word + 0.3 · cos_char",
        bullets: [
          "tf(t, d) — частота термина в документе (сублинейная шкала, чтобы повторы не давали линейный прирост); N = 56 564 реальные вакансии обучающего корпуса; min_df = 3, max_df = 0.4.",
          "Два канала: word (леммы и биграммы лемм, доля 0.7) и char (символьные n-граммы длины 3–5, доля 0.3 — ловит однокоренные слова и опечатки).",
          "Блоки не нормируются по отдельности — L2-нормируется только взвешенная сумма v(d) = L2_norm(∑ w_type(b) · tfidf(b)), поэтому длинный блок опыта законно весит больше короткого заголовка."
        ]
      },
      {
        heading: "3. Оценка опыта (Experience)",
        text: "Из резюме вырезается раздел опыта («Опыт работы», «Места работы», «Карьера», Work Experience) и разбивается на отдельные эпизоды E = {e_1, ..., e_m} по диапазонам дат. Каждый эпизод сравнивается с портретом вакансии той же TF-IDF-моделью и получает сходство s_i ∈ [0, 1]:",
        formula: "E_rel = {e_i ∈ E : sim(e_i, V) ≥ 0.15}   |   Experience(V, C) = ∑_{e_i ∈ E_rel} sim(e_i, V)",
        bullets: [
          "Разделы «Навыки», «Образование», «О себе» опытом не считаются; явное «нет опыта» отсекается. Если раздел не найден — оценка 0 со статусом not_found.",
          "Эпизод считается релевантным при сходстве не ниже порога θ = 0.15. Оценка опыта — сумма сходств только релевантных эпизодов (без деления на общее число эпизодов).",
          "Нерелевантные эпизоды (< 0.15) в оценку не входят — они вычленяются в отдельный список и показываются в выводе для прозрачности.",
          "Пример: три места работы со сходствами 0.40, 0.05, 0.20 → Experience = 0.40 + 0.20 = 0.60."
        ]
      },
      {
        heading: "4. Итоговое ранжирование и параметры формулы",
        text: "После расчёта метрик для всех кандидатов система сортирует их по убыванию среднего трёх оценок (веса 1/3 каждая фиксированы; доля word-канала 0.7, char-канала 0.3; порог опыта 0.15):",
        formula: "Key(C) = (Skills(V, C) + Text(V, C) + Experience(V, C)) / 3   (reverse = True)",
        bullets: [
          "Пример итога: Навыки 0.9, текст 0.6, опыт 0.3 → Total = (0.9 + 0.6 + 0.3) / 3 = 0.6.",
          "Ограничения: оценки — это сходство, а не вероятность найма; оценка опыта не ограничена единицей сверху при нескольких релевантных эпизодах; стаж в годах («от 3 лет») и отрицания в тексте пока не оцениваются."
        ]
      }
    ],
    priorities: [
      {
        rank: "1-й приоритет",
        name: "Total = (Skills + Text + Experience) / 3",
        desc: "Выше стоит кандидат с наибольшим средним трёх оценок (сортировка по убыванию Total)."
      },
      {
        rank: "2-й приоритет",
        name: "Стабильность сортировки",
        desc: "При равенстве итогов порядок определяется стабильностью сортировки по исходному списку резюме."
      }
    ]
  }
};

export default function App() {
  const [activeTab, setActiveTab] = useState("scoring");
  const [scoringMode, setScoringMode] = useState("tfidf");
  const [selectedDocAlgo, setSelectedDocAlgo] = useState("tfidf");

  const [vacFiles, setVacFiles] = useState([]);
  const [resFiles, setResFiles] = useState([]);
  const [skillsFile, setSkillsFile] = useState(null);
  const [uploadStats, setUploadStats] = useState(null);
  const [loading, setLoading] = useState(false);

  const [algorithms, setAlgorithms] = useState([]);
  const [minScore, setMinScore] = useState(0);
  const [vacancyIdx, setVacancyIdx] = useState(0);
  const [page, setPage] = useState(1);

  const [tfidfData, setTfidfData] = useState(null);
  const [fulltextData, setFulltextData] = useState(null);

  const [isVacExpanded, setIsVacExpanded] = useState(false);
  const [expandedResumes, setExpandedResumes] = useState({});
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(`${API_BASE}/algorithms`)
      .then((r) => r.json())
      .then(setAlgorithms)
      .catch(() => setError("Бэкенд недоступен. Запустите FastAPI на порту 8000."));
  }, []);

  const fetchScoringResults = async (mode, targetPage, threshold, vIdx) => {
    const params = new URLSearchParams({
      min_score: threshold,
      vacancy_idx: vIdx,
      page: targetPage,
      page_size: 10,
    });
    if (mode === "tfidf") {
      params.set("algorithm", "tfidf");
      const resp = await fetch(`${API_BASE}/match?${params}`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Ошибка расчёта по навыкам");
      setTfidfData(data);
    } else {
      const resp = await fetch(`${API_BASE}/fulltext-match-state?${params}`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Ошибка полнотекстового расчёта");
      setFulltextData(data);
    }
    setExpandedResumes({});
  };

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!vacFiles || vacFiles.length === 0 || !resFiles || resFiles.length === 0) {
      setError("Выберите файл вакансии и хотя бы один файл резюме (.csv, .json или .txt).");
      return;
    }
    setLoading(true);
    setError("");

    const formData = new FormData();
    Array.from(vacFiles).forEach((f) => formData.append("vacancies_files", f));
    Array.from(resFiles).forEach((f) => formData.append("resumes_files", f));
    if (skillsFile) formData.append("skills_file", skillsFile);

    try {
      const resp = await fetch(`${API_BASE}/upload?sample_limit=1000`, {
        method: "POST",
        body: formData,
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Ошибка загрузки");

      setUploadStats(data);
      setTfidfData(null);
      setFulltextData(null);
      setVacancyIdx(0);
      setPage(1);
      setIsVacExpanded(false);

      await fetchScoringResults(scoringMode, 1, minScore, 0);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleSwitchScoringMode = async (newMode) => {
    if (newMode === scoringMode) return;
    setScoringMode(newMode);
    setError("");
    setPage(1);
    setExpandedResumes({});

    if (!uploadStats) return;

    setLoading(true);
    try {
      await fetchScoringResults(newMode, 1, minScore, vacancyIdx);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const applyFilters = async (newPage = 1) => {
    setPage(newPage);
    if (!uploadStats) return;
    setLoading(true);
    setError("");
    try {
      await fetchScoringResults(scoringMode, newPage, minScore, vacancyIdx);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const toggleResumeText = (id) => {
    setExpandedResumes((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const currentDoc = ALGO_DOCS[selectedDocAlgo];
  const activeData = scoringMode === "tfidf" ? tfidfData : fulltextData;

  const cleanTitle = (t) =>
    String(t || "")
      .replace(/^(?:желаемая\s+должность|должность|вакансия|резюме|позиция|специальность|desired\s+position|job\s+title|position|role|title)\s*[:\-—–]\s*/i, "")
      .trim();

  const renderPagination = (totalPages) => {
    if (!totalPages || totalPages <= 1) return null;

    const pages = [];
    if (totalPages <= 7) {
      for (let i = 1; i <= totalPages; i++) pages.push(i);
    } else {
      pages.push(1);
      if (page > 3) pages.push("...");
      const start = Math.max(2, page - 1);
      const end = Math.min(totalPages - 1, page + 1);
      for (let i = start; i <= end; i++) pages.push(i);
      if (page < totalPages - 2) pages.push("...");
      pages.push(totalPages);
    }

    return (
      <div className="pagination-bar" style={{ gap: "6px", flexWrap: "wrap" }}>
        <button
          type="button"
          className="btn-secondary"
          disabled={page <= 1 || loading}
          onClick={() => applyFilters(page - 1)}
        >
          ← Назад
        </button>

        <div style={{ display: "flex", alignItems: "center", gap: "6px", flexWrap: "wrap" }}>
          {pages.map((pItem, idx) =>
            pItem === "..." ? (
              <span
                key={`dots_${idx}`}
                style={{ padding: "0 6px", color: "var(--text-secondary)", userSelect: "none" }}
              >
                ...
              </span>
            ) : (
              <button
                key={`page_${pItem}`}
                type="button"
                className="btn-secondary"
                disabled={loading}
                onClick={() => applyFilters(pItem)}
                style={
                  pItem === page
                    ? {
                        backgroundColor: "#e5e7eb",
                        borderColor: "#9ca3af",
                        color: "#111827",
                        fontWeight: 600,
                      }
                    : { minWidth: "38px" }
                }
              >
                {pItem}
              </button>
            )
          )}
        </div>

        <button
          type="button"
          className="btn-secondary"
          disabled={page >= totalPages || loading}
          onClick={() => applyFilters(page + 1)}
        >
          Вперёд →
        </button>
      </div>
    );
  };

  return (
    <div>
      {/* ЧЁРНЫЙ НАВБАР */}
      <nav className="navbar">
        <div className="navbar-inner">
          <div className="navbar-brand">
            <span className="brand-mark">SM</span>
            <span>Skill Matcher</span>
          </div>

          <div className="nav-links">
            <button
              type="button"
              className={`nav-tab ${activeTab === "scoring" ? "active" : ""}`}
              onClick={() => { setActiveTab("scoring"); setError(""); }}
            >
              Оценка кандидатов
            </button>
            <button
              type="button"
              className={`nav-tab ${activeTab === "info" ? "active" : ""}`}
              onClick={() => { setActiveTab("info"); setError(""); }}
            >
              Инфо об алгоритмах
            </button>
          </div>

          <div className="nav-status">
            <span className={`nav-status-dot ${algorithms.length === 0 ? "offline" : ""}`} />
            {algorithms.length > 0 ? "API подключено" : "Нет связи с API"}
          </div>
        </div>
      </nav>

      <div className="page-wrapper" style={{ paddingTop: "28px" }}>
        {error && <div className="error-banner">{error}</div>}

        {/* ЕДИНАЯ ВКЛАДКА: ОЦЕНКА КАНДИДАТОВ */}
        {activeTab === "scoring" && (
          <>
            {/* ПЕРЕКЛЮЧАТЕЛЬ АЛГОРИТМОВ ВВЕРХУ ВКЛАДКИ */}
            <div className="algo-switcher" style={{ marginBottom: "20px" }}>
              <button
                type="button"
                className={`algo-switch-btn ${scoringMode === "tfidf" ? "active" : ""}`}
                onClick={() => handleSwitchScoringMode("tfidf")}
              >
                Скоринг по навыкам
              </button>
              <button
                type="button"
                className={`algo-switch-btn ${scoringMode === "fulltext" ? "active" : ""}`}
                onClick={() => handleSwitchScoringMode("fulltext")}
              >
                Полнотекстовый скоринг
              </button>
            </div>

            {/* ШАГ 1: ЕДИНАЯ ЗАГРУЗКА ДАННЫХ */}
            <form onSubmit={handleUpload} className="card">
              <div className="card-header">
                <h2 className="card-title">
                  <span className="step-badge">1</span>
                  Загрузка датасетов
                </h2>
              </div>

              <div className="grid-3">
                <label className="file-drop">
                  <span className="file-drop-label">Вакансии (.csv / .json / .txt)</span>
                  <span className="file-drop-name">
                    {vacFiles.length > 1
                      ? `Выбрано файлов: ${vacFiles.length}`
                      : vacFiles.length === 1
                      ? vacFiles[0].name
                      : "Выберите файл или несколько .txt..."}
                  </span>
                  <input
                    type="file"
                    accept=".csv,.json,.txt"
                    multiple
                    onChange={(e) => setVacFiles(e.target.files)}
                  />
                </label>

                <label className="file-drop">
                  <span className="file-drop-label">Резюме (.csv / .json / .txt)</span>
                  <span className="file-drop-name">
                    {resFiles.length > 1
                      ? `Выбрано файлов: ${resFiles.length}`
                      : resFiles.length === 1
                      ? resFiles[0].name
                      : "Выберите файл или несколько .txt..."}
                  </span>
                  <input
                    type="file"
                    accept=".csv,.json,.txt"
                    multiple
                    onChange={(e) => setResFiles(e.target.files)}
                  />
                </label>

                <label className="file-drop">
                  <span className="file-drop-label">Словарь навыков (опционально)</span>
                  <span className="file-drop-name">
                    {skillsFile ? skillsFile.name : "По умолчанию: skills_dict_v3.json"}
                  </span>
                  <input
                    type="file"
                    accept=".json"
                    onChange={(e) => setSkillsFile(e.target.files[0])}
                  />
                </label>
              </div>

              <button type="submit" disabled={loading} className="btn-primary">
                {loading ? "Выполняется расчёт..." : "Загрузить и рассчитать"}
              </button>

              {uploadStats && (
                <div className="stats-banner">
                  <span>Вакансий в буфере: <strong>{uploadStats.vacancies_count}</strong></span>
                  <span>Резюме в выборке: <strong>{uploadStats.resumes_count}</strong></span>
                  <span>Навыков в словаре: <strong>{uploadStats.skills_count}</strong></span>
                </div>
              )}
            </form>

            {/* ШАГ 2: ЕДИНЫЕ ПАРАМЕТРЫ РАНЖИРОВАНИЯ */}
            <section className="card">
              <div className="card-header">
                <h2 className="card-title">
                  <span className="step-badge">2</span>
                  Параметры ранжирования
                </h2>
              </div>

              <div className="controls-row">
                <div className="field-group" style={{ width: "160px" }}>
                  <label>Планка оценки (мин. %)</label>
                  <input
                    className="input-control"
                    type="number"
                    min="0"
                    max="100"
                    step="5"
                    value={minScore}
                    onChange={(e) => setMinScore(Number(e.target.value))}
                  />
                </div>

                <div className="field-group" style={{ flex: "1 1 280px" }}>
                  <label>Целевая вакансия</label>
                  <select
                    className="input-control"
                    value={vacancyIdx}
                    disabled={!uploadStats?.vacancies_list?.length}
                    onChange={(e) => {
                      setVacancyIdx(Number(e.target.value));
                      setIsVacExpanded(false);
                    }}
                  >
                    {uploadStats?.vacancies_list ? (
                      uploadStats.vacancies_list.map((v) => (
                        <option key={v.index} value={v.index}>
                          #{v.index} - {cleanTitle(v.title)}
                        </option>
                      ))
                    ) : (
                      <option value={0}>Сначала загрузите датасеты</option>
                    )}
                  </select>
                </div>

                <button
                  type="button"
                  onClick={() => applyFilters(1)}
                  disabled={!uploadStats || loading}
                  className="btn-primary"
                >
                  Применить
                </button>
              </div>
            </section>

            {/* КАРТОЧКА ЦЕЛЕВОЙ ВАКАНСИИ */}
            {activeData?.vacancy && (
              <section className="card vacancy-card">
                <div className="card-header" style={{ marginBottom: "8px" }}>
                  <h2 className="card-title">
                    <span className="rank-pill">#{activeData.vacancy.index}</span>
                    {cleanTitle(activeData.vacancy.title)}
                  </h2>
                  <span className="results-meta">
                    Требуется навыков: <strong>{activeData.vacancy.skills?.length || 0}</strong>
                  </span>
                </div>

                {activeData.vacancy.skills?.length > 0 && (
                  <div className="tags-wrap">
                    {activeData.vacancy.skills.map((s) => (
                      <span key={s} className="tag tag-neutral">{s}</span>
                    ))}
                  </div>
                )}

                {activeData.vacancy.text && (
                  <div>
                    <div className={`vacancy-text-box ${isVacExpanded ? "expanded" : ""}`}>
                      {activeData.vacancy.text}
                    </div>
                    {activeData.vacancy.text.length > 260 && (
                      <button
                        type="button"
                        className="toggle-text-btn"
                        onClick={() => setIsVacExpanded(!isVacExpanded)}
                      >
                        {isVacExpanded ? "Свернуть текст вакансии ↑" : "Показать текст вакансии полностью ↓"}
                      </button>
                    )}
                  </div>
                )}
              </section>
            )}

            {/* РЕЗУЛЬТАТЫ: РЕЖИМ 1 — СКОРИНГ ПО НАВЫКАМ (TF-IDF) */}
            {scoringMode === "tfidf" && tfidfData && (
              <section>
                <div className="results-header">
                  <h2>Подходящие кандидаты ({tfidfData.total ?? tfidfData.items?.length ?? 0})</h2>
                  <span className="results-meta">
                    Алгоритм: <strong>Скоринг по навыкам (TF-IDF)</strong> · Страница {tfidfData.page || 1} из {tfidfData.total_pages || 1}
                  </span>
                </div>

                {tfidfData.items.length === 0 ? (
                  <div className="card" style={{ textAlign: "center", color: "var(--text-secondary)" }}>
                    Нет кандидатов с оценкой ≥ <strong>{minScore}%</strong>. Попробуйте снизить планку оценки.
                  </div>
                ) : (
                  tfidfData.items.map((item, i) => {
                    const rank = ((tfidfData.page || 1) - 1) * (tfidfData.page_size || 10) + i + 1;
                    const cardKey = `tfidf_${item.resume_id}_${i}`;
                    const isExpanded = !!expandedResumes[cardKey];
                    return (
                      <article key={cardKey} className="candidate-card">
                        <div className="candidate-top">
                          <div className="candidate-identity">
                            <span className="rank-pill">#{rank}</span>
                            <span className="candidate-title">{cleanTitle(item.title)}</span>
                            <span className="candidate-id">ID {item.resume_id}</span>
                          </div>

                          <div className="score-wrapper">
                            <div className="progress-track">
                              <div className="progress-fill" style={{ width: `${Math.min(item.score, 100)}%` }} />
                            </div>
                            <span className="score-value">{item.score}%</span>
                          </div>
                        </div>

                        <div className="skills-section">
                          <div>
                            <div className="skills-row-label">
                              Совпавшие навыки ({item.matched_skills.length})
                            </div>
                            <div className="tags-wrap">
                              {item.matched_skills.length > 0 ? (
                                item.matched_skills.map((s) => (
                                  <span key={s} className="tag tag-matched">{s}</span>
                                ))
                              ) : (
                                <span className="results-meta">Нет прямых совпадений по словарю</span>
                              )}
                            </div>
                          </div>

                          {item.missing_skills.length > 0 && (
                            <div>
                              <div className="skills-row-label">
                                Недостающие навыки ({item.missing_skills.length})
                              </div>
                              <div className="tags-wrap">
                                {item.missing_skills.map((s) => (
                                  <span key={s} className="tag tag-missing">{s}</span>
                                ))}
                              </div>
                            </div>
                          )}

                          {item.text && (
                            <div>
                              <button
                                type="button"
                                className="toggle-text-btn"
                                onClick={() => toggleResumeText(cardKey)}
                              >
                                {isExpanded ? "Скрыть текст резюме ↑" : "Показать полный текст резюме ↓"}
                              </button>
                              {isExpanded && (
                                <div className="vacancy-text-box expanded" style={{ marginTop: "10px" }}>
                                  {renderHighlightedText(
                                    item.text,
                                    item.matched_terms?.length > 0 ? item.matched_terms : item.matched_skills
                                  )}
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      </article>
                    );
                  })
                )}

                {renderPagination(tfidfData.total_pages)}
              </section>
            )}

            {/* РЕЗУЛЬТАТЫ: РЕЖИМ 2 — ПОЛНОТЕКСТОВЫЙ СКОРИНГ */}
            {scoringMode === "fulltext" && fulltextData && (
              <section>
                <div className="results-header">
                  <h2>Подходящие кандидаты ({fulltextData.total})</h2>
                  <span className="results-meta">
                    Алгоритм: <strong>Полнотекстовый скоринг</strong> · Страница {fulltextData.page} из {fulltextData.total_pages}
                  </span>
                </div>

                {fulltextData.items.length === 0 ? (
                  <div className="card" style={{ textAlign: "center", color: "var(--text-secondary)" }}>
                    Нет кандидатов с итоговой оценкой ≥ <strong>{minScore}%</strong>. Попробуйте снизить планку оценки.
                  </div>
                ) : (
                  fulltextData.items.map((item, i) => {
                    const rank = (fulltextData.page - 1) * fulltextData.page_size + i + 1;
                    const cardKey = `ft_${item.resume_id}_${i}`;
                    const isExpanded = !!expandedResumes[cardKey];
                    return (
                      <article key={cardKey} className="candidate-card">
                        <div className="candidate-top">
                          <div className="candidate-identity">
                            <span className="rank-pill">#{rank}</span>
                            <span className="candidate-title">{cleanTitle(item.title)}</span>
                            <span className="candidate-id">ID {item.resume_id}</span>
                          </div>

                          <div className="score-wrapper" style={{ gap: "16px", flexWrap: "wrap" }}>
                            <span className="results-meta">
                              Навыки: <strong>{item.skill_score.toFixed(3)}</strong> · Текст: <strong>{item.text_score.toFixed(3)}</strong> · Опыт: <strong>{item.exp_score.toFixed(3)}</strong>
                            </span>
                            <span className="score-value">{item.total_pct}%</span>
                          </div>
                        </div>

                        <div className="skills-section">
                          <div style={{ background: "#f8fafc", border: "1px solid var(--border)", borderRadius: "8px", padding: "12px 14px" }}>
                            {item.relevant_episodes && item.relevant_episodes.length > 0 && (
                              <div style={{ marginBottom: item.irrelevant_episodes?.length ? "10px" : 0 }}>
                                <div className="skills-row-label" style={{ color: "#15803d" }}>
                                  Релевантный опыт (сумма {item.exp_score.toFixed(3)}, порог ≥ 0.15)
                                </div>
                                {item.relevant_episodes.map((ep, epIdx) => (
                                  <div key={epIdx} style={{ fontSize: "13px", lineHeight: 1.5, marginTop: "4px", whiteSpace: "pre-wrap" }}>
                                    <strong>[{ep.score.toFixed(3)}]</strong> {ep.text}
                                  </div>
                                ))}
                              </div>
                            )}

                            {item.irrelevant_episodes && item.irrelevant_episodes.length > 0 && (
                              <div>
                                <div className="skills-row-label">
                                  Нерелевантный опыт (не входит в оценку, &lt; 0.15)
                                </div>
                                {item.irrelevant_episodes.map((ep, epIdx) => (
                                  <div key={epIdx} style={{ fontSize: "13px", color: "var(--text-secondary)", lineHeight: 1.5, marginTop: "4px", whiteSpace: "pre-wrap" }}>
                                    <strong>[{ep.score.toFixed(3)}]</strong> {ep.text}
                                  </div>
                                ))}
                              </div>
                            )}

                            {(!item.relevant_episodes || item.relevant_episodes.length === 0) &&
                             (!item.irrelevant_episodes || item.irrelevant_episodes.length === 0) && (
                              <div className="results-meta">
                                Опыт не найден в поддерживаемом разделе; оценка 0 (status: {item.exp_status}).
                              </div>
                            )}
                          </div>

                          <div>
                            <div className="skills-row-label">
                              Совпавшие термины по word-каналу ({item.matched_terms.length})
                            </div>
                            <div className="tags-wrap">
                              {item.matched_terms.length > 0 ? (
                                item.matched_terms.map((m) => (
                                  <span key={m.term} className="tag tag-matched">
                                    {m.term} ({m.weight})
                                  </span>
                                ))
                              ) : (
                                <span className="results-meta">Нет значимых совпадений</span>
                              )}
                            </div>
                          </div>

                          {item.missing_terms.length > 0 && (
                            <div>
                              <div className="skills-row-label">
                                Недостающие весомые термины вакансии ({item.missing_terms.length})
                              </div>
                              <div className="tags-wrap">
                                {item.missing_terms.map((t) => (
                                  <span key={t} className="tag tag-missing">{t}</span>
                                ))}
                              </div>
                            </div>
                          )}

                          {item.text && (
                            <div>
                              <button
                                type="button"
                                className="toggle-text-btn"
                                onClick={() => toggleResumeText(cardKey)}
                              >
                                {isExpanded ? "Скрыть текст резюме ↑" : "Показать полный текст резюме ↓"}
                              </button>
                              {isExpanded && (
                                <div className="vacancy-text-box expanded" style={{ marginTop: "10px" }}>
                                  {renderHighlightedText(item.text, item.highlight_terms)}
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      </article>
                    );
                  })
                )}

                {renderPagination(fulltextData.total_pages)}
              </section>
            )}
          </>
        )}

        {/* ВКЛАДКА 2: ИНФО ОБ АЛГОРИТМАХ */}
        {activeTab === "info" && (
          <div>
            <div style={{ marginBottom: "20px" }}>
              <h1 style={{ margin: "0 0 6px", fontSize: "24px", fontWeight: 700 }}>
                Методология и алгоритмы оценки
              </h1>
              <p style={{ margin: 0, fontSize: "14px", color: "var(--text-secondary)" }}>
                Выберите алгоритм ниже, чтобы посмотреть математическую формулу расчёта и правила сортировки кандидатов.
              </p>
            </div>

            <div className="algo-switcher">
              <button
                type="button"
                className={`algo-switch-btn ${selectedDocAlgo === "tfidf" ? "active" : ""}`}
                onClick={() => setSelectedDocAlgo("tfidf")}
              >
                Скоринг по навыкам
              </button>
              <button
                type="button"
                className={`algo-switch-btn ${selectedDocAlgo === "second" ? "active" : ""}`}
                onClick={() => setSelectedDocAlgo("second")}
              >
                Полнотекстовый скоринг
              </button>
            </div>

            <article className="card">
              <div style={{ marginBottom: currentDoc.steps.length > 0 ? "12px" : "0" }}>
                <span className="tag tag-matched" style={{ marginBottom: "10px" }}>
                  {currentDoc.badge}
                </span>
                <h2 style={{ margin: "8px 0 10px", fontSize: "20px", fontWeight: 700 }}>
                  {currentDoc.title}
                </h2>
                <p style={{ margin: 0, fontSize: "14.5px", color: "var(--text-secondary)", lineHeight: 1.65 }}>
                  {currentDoc.lead}
                </p>
              </div>

              {currentDoc.steps.map((step, idx) => (
                <div key={idx} className="doc-section">
                  <h3>{step.heading}</h3>
                  <p>{step.text}</p>
                  <div className="formula-box">{step.formula}</div>
                  <ul className="doc-list">
                    {step.bullets.map((b, bIdx) => (
                      <li key={bIdx}>{b}</li>
                    ))}
                  </ul>
                </div>
              ))}

              {currentDoc.priorities.length > 0 && (
                <div className="doc-section">
                  <h3>Приоритет сортировки кандидатов</h3>
                  <p>
                    После расчёта метрик для всех резюме система ранжирует кандидатов по кортежу критериев в порядке убывания:
                  </p>
                  <div className="priority-grid">
                    {currentDoc.priorities.map((p, idx) => (
                      <div key={idx} className="priority-item">
                        <span className="priority-num">{p.rank}</span>
                        <div style={{ fontWeight: 600, fontSize: "14.5px", marginBottom: "4px" }}>
                          {p.name}
                        </div>
                        <div style={{ fontSize: "13px", color: "var(--text-secondary)", lineHeight: 1.5 }}>
                          {p.desc}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </article>
          </div>
        )}
      </div>
    </div>
  );
}
