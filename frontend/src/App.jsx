import { useState, useRef, useEffect } from 'react';
import { uploadPDF, askQuestion, deleteSession } from './api';
import './App.css';

function formatPageSources(usedPages) {
  if (!Array.isArray(usedPages) || usedPages.length === 0) return [];

  const uniquePages = [
    ...new Set(
      usedPages
        .map((page) => Number(page))
        .filter((page) => Number.isInteger(page) && page > 0)
    ),
  ].sort((a, b) => a - b);

  return uniquePages.map((page) => `Str. ${page}`);
}

// Formats inline Markdown elements (**bold**, *italic*, `code`)
function renderInlineMarkdown(text) {
  const tokens = text.split(/(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g);

  return tokens.map((token, idx) => {
    if (token.startsWith('**') && token.endsWith('**') && token.length > 4) {
      return <strong key={idx}>{token.slice(2, -2)}</strong>;
    }
    if (token.startsWith('*') && token.endsWith('*') && token.length > 2) {
      return <em key={idx}>{token.slice(1, -1)}</em>;
    }
    if (token.startsWith('`') && token.endsWith('`') && token.length > 2) {
      return (
        <code key={idx} className="inline-code">
          {token.slice(1, -1)}
        </code>
      );
    }
    return token;
  });
}

// Transforms structured Markdown response into neat HTML blocks
function FormattedMessage({ content }) {
  const lines = content.split('\n');
  const elements = [];
  let listItems = [];
  let listType = null;

  const flushList = (keyPrefix) => {
    if (listItems.length === 0) return;

    const ListTag = listType === 'ol' ? 'ol' : 'ul';
    elements.push(
      <ListTag key={`${keyPrefix}-${listType}`} className="msg-list">
        {listItems.map((item, i) => (
          <li key={i}>{renderInlineMarkdown(item)}</li>
        ))}
      </ListTag>
    );

    listItems = [];
    listType = null;
  };

  lines.forEach((rawLine, index) => {
    const line = rawLine.trim();

    if (!line) {
      flushList(`empty-${index}`);
      return;
    }

    const headingMatch = line.match(/^#{1,6}\s+(.*)$/);
    if (headingMatch) {
      flushList(`h-${index}`);
      const cleanHeading = headingMatch[1].replace(/\*\*/g, '');
      elements.push(
        <h4 key={`h-${index}`} className="msg-heading">
          {cleanHeading}
        </h4>
      );
      return;
    }

    const ulMatch = line.match(/^[-*•]\s+(.*)$/);
    if (ulMatch) {
      if (listType === 'ol') flushList(`switch-${index}`);
      listType = 'ul';
      listItems.push(ulMatch[1]);
      return;
    }

    const olMatch = line.match(/^\d+[.)]\s+(.*)$/);
    if (olMatch) {
      if (listType === 'ul') flushList(`switch-${index}`);
      listType = 'ol';
      listItems.push(olMatch[1]);
      return;
    }

    flushList(`p-${index}`);
    elements.push(
      <p key={`p-${index}`} className="msg-paragraph">
        {renderInlineMarkdown(line)}
      </p>
    );
  });

  flushList('end');

  return <div className="formatted-content">{elements}</div>;
}

// Pulls out a readable error message from the API response
function extractErrorMessage(err, fallback) {
  if (!err) return fallback;
  if (typeof err === 'string') return err;
  if (Array.isArray(err.detail)) {
    return err.detail.map((d) => d.msg || String(d)).join(', ');
  }
  if (typeof err.message === 'string' && err.message !== '[object Object]') {
    return err.message;
  }
  return fallback;
}

function PdfIcon() {
  return (
    <svg
      className="pdf-icon"
      width="20"
      height="20"
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
    >
      <path
        d="M14 2H6C4.89543 2 4 2.89543 4 4V20C4 21.1046 4.89543 22 6 22H18C19.1046 22 20 21.1046 20 20V8L14 2Z"
        fill="rgba(248, 81, 73, 0.14)"
        stroke="#f85149"
        strokeWidth="1.75"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M14 2V8H20"
        stroke="#f85149"
        strokeWidth="1.75"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <rect x="6" y="13" width="12" height="5.5" rx="1.5" fill="#f85149" />
      <text
        x="12"
        y="17"
        textAnchor="middle"
        fill="#ffffff"
        fontSize="4.6"
        fontWeight="700"
        fontFamily="sans-serif"
        letterSpacing="0.3"
      >
        PDF
      </text>
    </svg>
  );
}

function App() {
  const [sessionId, setSessionId] = useState(null);
  const [fileName, setFileName] = useState('');
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isUploading, setIsUploading] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState('');

  const fileInputRef = useRef(null);
  const messagesEndRef = useRef(null);

  const trimmedInput = input.trim();
  const isTooShort = trimmedInput.length > 0 && trimmedInput.length < 3;

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (file.type !== 'application/pdf') {
      setError('Molimo odaberite isključivo PDF dokument.');
      e.target.value = '';
      return;
    }

    setError('');
    setIsUploading(true);

    try {
      if (sessionId) {
        await deleteSession(sessionId).catch(() => {});
      }

      const data = await uploadPDF(file);
      setSessionId(data.session_id);
      setFileName(file.name);
      setInput('');
      setMessages([
        {
          role: 'assistant',
          content: `Dokument "${file.name}" je spreman. Postavi pitanje u vezi njegovog sadržaja.`,
          sources: [],
        },
      ]);
    } catch (err) {
      setError(extractErrorMessage(err, 'Greška prilikom učitavanja PDF-a.'));
    } finally {
      setIsUploading(false);
      e.target.value = '';
    }
  };

  const handleSend = async (e) => {
    e.preventDefault();
    if (!sessionId || isLoading || isUploading || trimmedInput.length < 3) return;

    const userQuestion = trimmedInput;
    setError('');
    setInput('');
    setMessages((prev) => [...prev, { role: 'user', content: userQuestion }]);
    setIsLoading(true);

    try {
      const data = await askQuestion(sessionId, userQuestion);
      const answerText = String(data.answer || '').trim() || 'Nema odgovora sa servera.';
      const sources = data.has_answer ? formatPageSources(data.used_pages) : [];

      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: answerText,
          sources,
        },
      ]);
    } catch (err) {
      setError(extractErrorMessage(err, 'Greška prilikom slanja upita. Pokušajte ponovo.'));
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="app-container">
      <header className="chat-header">
        <div className="header-brand">
          <h1>AI chat sa PDF dokumentom</h1>
          {fileName ? (
            <div className="document-pill" title={fileName}>
              <PdfIcon />
              <span className="document-name">{fileName}</span>
            </div>
          ) : (
            <span className="header-subtitle">AI pretraga i analiza sadržaja dokumenta</span>
          )}
        </div>

        <div className="header-actions">
          <input
            type="file"
            accept=".pdf"
            ref={fileInputRef}
            onChange={handleFileUpload}
            hidden
          />
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => fileInputRef.current?.click()}
            disabled={isUploading || isLoading}
          >
            {isUploading ? 'Učitavanje...' : fileName ? 'Učitaj novi PDF' : 'Učitaj PDF'}
          </button>
        </div>
      </header>

      {error && (
        <div className="error-banner">
          <span>{error}</span>
          <button
            type="button"
            className="error-close"
            onClick={() => setError('')}
            aria-label="Zatvori obavještenje"
          >
            ✕
          </button>
        </div>
      )}

      <main className="chat-messages">
        {!sessionId && !isUploading ? (
          <div className="empty-state">
            <h2>Nema aktivnog dokumenta</h2>
            <p>Klikni na „Učitaj PDF“ u gornjem desnom uglu da započneš razgovor.</p>
          </div>
        ) : (
          messages.map((msg, index) => (
            <div
              key={index}
              className={`message-row ${msg.role === 'user' ? 'user-row' : 'assistant-row'}`}
            >
              <div className={`message-bubble ${msg.role}`}>
                {msg.role === 'assistant' ? (
                  <FormattedMessage content={msg.content} />
                ) : (
                  <p className="msg-paragraph">{msg.content}</p>
                )}

                {msg.sources && msg.sources.length > 0 && (
                  <div className="sources">
                    <span className="sources-label">Izvori:</span>
                    {msg.sources.map((src, i) => (
                      <span key={i} className="source-tag">
                        {src}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))
        )}

        {isLoading && (
          <div className="message-row assistant-row">
            <div className="message-bubble assistant typing">Pretražujem dokument...</div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </main>

      <footer className="chat-footer">
        <form className="chat-input-form" onSubmit={handleSend}>
          <input
            type="text"
            placeholder={
              sessionId
                ? 'Postavi pitanje o dokumentu (min. 3 karaktera)...'
                : 'Prvo učitaj PDF dokument iznad...'
            }
            value={input}
            onChange={(e) => {
              setInput(e.target.value);
              if (error) setError('');
            }}
            disabled={!sessionId || isLoading || isUploading}
          />
          <button
            type="submit"
            className="btn btn-primary"
            disabled={!sessionId || trimmedInput.length < 3 || isLoading || isUploading}
          >
            Pošalji
          </button>
        </form>
        {isTooShort && (
          <div className="input-hint">Unesite najmanje 3 karaktera da biste poslali upit.</div>
        )}
      </footer>
    </div>
  );
}

export default App;