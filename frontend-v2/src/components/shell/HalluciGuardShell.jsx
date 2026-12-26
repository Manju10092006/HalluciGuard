import React, { useState, useEffect, useRef } from 'react'
import { HalluciGuardSidebar } from './HalluciGuardSidebar'
import { ChatHeader } from './ChatHeader'
import { EmptyVerificationState } from '../empty/EmptyVerificationState'
import { Conversation } from '../conversation/Conversation'
import { VerificationComposer } from '../composer/VerificationComposer'
import { AppearanceModal } from '../modals/AppearanceModal'
import { SettingsModal } from '../modals/SettingsModal'
import { SourceDrawer } from '../modals/SourceDrawer'
import { verifyChatQuery, VerificationDisplayLimitError } from '../../lib/verify-chat.mjs'
import { restoreEvidenceFocus } from '../../lib/evidence-focus.mjs'
import { PAGE_HISTORY_LIMITS, attemptCount, sessionAdmission, replaceSession, removeSession, createRequestGate } from '../../lib/page-history.mjs'

export function HalluciGuardShell() {

  // Theme & Appearance State
  const [theme, setTheme] = useState(() => (typeof window !== 'undefined' ? localStorage.getItem('hg_theme') : null) || 'light')
  const [atmosphere, setAtmosphere] = useState(() => (typeof window !== 'undefined' ? localStorage.getItem('hg_atmosphere') : null) || 'mesh')
  const [density, setDensity] = useState(() => (typeof window !== 'undefined' ? localStorage.getItem('hg_density') : null) || 'comfortable')

  const [notice, setNotice] = useState('')
  const requestGateRef = useRef(null)
  if (!requestGateRef.current) requestGateRef.current = createRequestGate()
  const requestGate = requestGateRef.current
  const [isAppearanceOpen, setIsAppearanceOpen] = useState(false)
  const [isSettingsOpen, setIsSettingsOpen] = useState(false)
  const sourceTriggerRef = useRef(null)
  const workspaceRef = useRef(null)
  const [activeSource, setActiveSource] = useState(null)
  const [isSourceDrawerOpen, setIsSourceDrawerOpen] = useState(false)

  // Sidebar Layout State
  const [sidebarCollapsed, setSidebarCollapsed] = useState(true)
  const [isMobileSidebarOpen, setIsMobileSidebarOpen] = useState(false)
  const [activeNav, setActiveNav] = useState('home')

  // Verification Sessions & Active Conversation
  const [recentSessions, setRecentSessions] = useState([])
  const historyRef = useRef([])
  const recordSession = (session) => {
    historyRef.current = replaceSession(historyRef.current, session)
    setRecentSessions(historyRef.current)
  }
  const [activeSessionId, setActiveSessionId] = useState(null)
  const [activeSession, setActiveSession] = useState(null)
  const [isLoading, setIsLoading] = useState(false)

  // Apply Theme & Atmosphere
  useEffect(() => {
    localStorage.setItem('hg_theme', theme)
    const root = document.documentElement
    if (theme === 'system') {
      const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches
      root.setAttribute('data-theme', prefersDark ? 'dark' : 'light')
    } else {
      root.setAttribute('data-theme', theme)
    }
  }, [theme])

  useEffect(() => {
    localStorage.setItem('hg_atmosphere', atmosphere)
    if (atmosphere === 'mesh') {
      document.body.classList.add('wallpaper-mesh')
    } else {
      document.body.classList.remove('wallpaper-mesh')
    }
  }, [atmosphere])

  useEffect(() => {
    localStorage.setItem('hg_density', density)
  }, [density])

  useEffect(() => () => requestGate.dispose(), [requestGate])
  const showFlowNotice = () => setNotice('Workflow creation is not connected in this workspace.')
  const showAuthNotice = () => setNotice('This is a guest session. Account actions are not connected here.')

  // Select an existing recent session
  const handleSelectSession = (id) => {
    if (requestGate.busy()) return
    const found = historyRef.current.find((s) => s.id === id)
    if (found) {
      setNotice('')
      setActiveSource(null)
      setIsSourceDrawerOpen(false)
      setActiveSessionId(id)
      setActiveSession(found)
      setActiveNav('verify')
    }
  }

  // Start a new verification (reset to empty state)
  const handleNewVerification = () => {
    if (requestGate.busy()) return
    setNotice('')
    setActiveSource(null)
    setIsSourceDrawerOpen(false)
    setActiveSessionId(null)
    setActiveSession(null)
    setActiveNav('home')
  }

  const handleRemoveConversation = () => {
    if (requestGate.busy() || !activeSessionId) return
    if (!window.confirm('Remove this chat, including its queries and evidence, from this page? It cannot be restored.')) return
    historyRef.current = removeSession(historyRef.current, activeSessionId)
    setRecentSessions(historyRef.current)
    handleNewVerification()
    setNotice('Chat removed from this page’s history. No server-side history was changed.')
  }

  // Open primary source in slide-out drawer
  const handleOpenSource = (source, trigger) => {
    sourceTriggerRef.current = trigger || null
    setActiveSource(source)
    setIsSourceDrawerOpen(true)
  }

  const handleRestoreSourceFocus = (event) => {
    const opener = sourceTriggerRef.current
    sourceTriggerRef.current = null
    restoreEvidenceFocus(event, opener, workspaceRef.current)
  }

  // The route renders the response contract, never a keyword-generated verdict.
  // Return false on admission denial so composers keep the user's draft.
  const handleSendMessage = ({ text, evidenceAttachment }) => {
    if (typeof text !== 'string' || !text.trim() || requestGate.busy()) return false
    if (text.length > 20000) {
      setNotice('Use at most 20,000 characters. No query was sent.')
      return false
    }
    const admission = sessionAdmission(historyRef.current, activeSessionId)
    if (admission) {
      const message = admission === 'conversation_limit'
        ? `This chat has reached its ${PAGE_HISTORY_LIMITS.attemptsPerConversation}-attempt limit. Start a new chat; your earlier results remain in page history.`
        : 'Page history is full. Open a saved chat and explicitly remove it before sending another query.'
      setNotice(message + ' No query was sent.')
      return false
    }
    if (evidenceAttachment) {
      setNotice('Attachments are not sent to the verifier. Remove the attachment and use text only.')
      return false
    }
    const backendUrl = process.env.NEXT_PUBLIC_BACKEND_URL ||
      (process.env.NODE_ENV === 'development' ? 'http://localhost:8000' : '')
    if (!backendUrl) {
      setNotice('The verification service is not configured for this workspace. No query was sent.')
      return false
    }
    const previousSession = historyRef.current.find((entry) => entry.id === activeSessionId)
    const newSessionId = previousSession?.id || crypto.randomUUID()
    const initialMessages = [...(previousSession?.messages || []), {
      id: crypto.randomUUID(), sender: 'user', text, timestamp: 'Just now',
    }]
    const session = {
      id: newSessionId,
      title: previousSession?.title || (text.length > 48 ? `${text.slice(0, 48)}…` : text),
      timeGroup: 'Today', timestamp: 'Just now', query: text,
      statusBadge: 'Awaiting verifier', statusBadgeTone: 'insufficient',
      messages: initialMessages,
    }

    const controller = requestGate.start()
    if (!controller) return false
    recordSession(session)
    setNotice('')
    setActiveSessionId(newSessionId)
    setActiveSession(session)
    setIsLoading(true)
    const run = async () => {
      const timeout = setTimeout(() => controller.abort(), 180000)
      try {
        const result = await verifyChatQuery(text, { backendUrl, signal: controller.signal })
        if (!requestGate.owns(controller)) return
        if (controller.signal.aborted) throw new Error('Request ended')
        const completed = {
          ...session, status: result.status, statusBadge: result.statusTitle, statusBadgeTone: result.statusTone,
          messages: [...initialMessages, { ...result, id: crypto.randomUUID(), sender: 'halluciguard', timestamp: 'Just now' }],
        }
        setActiveSession(completed)
        recordSession(completed)
      } catch (error) {
        if (!requestGate.owns(controller)) return
        setNotice(error instanceof VerificationDisplayLimitError
          ? 'The verifier response exceeds this workspace’s display limits. No part of that response was shown. Try a narrower query.'
          : controller.signal.aborted
            ? 'No verification result arrived before the request ended. You can retry.'
            : 'No verification result was received. Check the service connection and try again.')
        const failed = { ...session, statusBadge: 'No result' }
        setActiveSession(failed)
        // Count unsuccessful attempts too, so repeated failures do not bypass
        // the history budget or silently lose the submitted query on navigation.
        recordSession(failed)
      } finally {
        clearTimeout(timeout)
        if (requestGate.owns(controller)) {
          requestGate.finish(controller)
          setIsLoading(false)
        }
      }
    }
    void run()
    return true
  }

  const isHome = !activeSession

  return (
    <div className="halluciguard-app-shell">
      {/* Persistent Left Sidebar */}
      <HalluciGuardSidebar
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed(!sidebarCollapsed)}
        activeNav={activeNav}
        setActiveNav={setActiveNav}
        onNewVerification={handleNewVerification}
        onOpenCreateFlow={showFlowNotice}
        onOpenAuth={showAuthNotice}
        user={null}
        recentSessions={recentSessions}
        activeSessionId={activeSessionId}
        onSelectSession={handleSelectSession}
        isMobileOpen={isMobileSidebarOpen}
        onCloseMobile={() => setIsMobileSidebarOpen(false)}
      />

      {/* Main Chat Workspace */}
      <div className="chat-workspace-area">
        {/* Minimal Top Bar (Active Conversation Only) */}
        {!isHome && (
          <ChatHeader
            title={activeSession?.title}
            statusBadge={activeSession?.statusBadge}
            statusTone={activeSession?.statusBadgeTone}
            onToggleSidebar={() => {
              if (typeof window !== 'undefined' && window.innerWidth <= 768) {
                setIsMobileSidebarOpen(true)
              } else {
                setSidebarCollapsed(!sidebarCollapsed)
              }
            }}
            sidebarCollapsed={sidebarCollapsed}
            onOpenAppearance={() => setIsAppearanceOpen(true)}
            onOpenSettings={() => setIsSettingsOpen(true)}
            onOpenCreateFlow={showFlowNotice}
            onOpenAuth={showAuthNotice}
            user={null}
            isHome={isHome}
          />
        )}

        {/* Workspace Central Stage */}
        <main className="chat-main-viewport" ref={workspaceRef} tabIndex={-1}>
          {notice && <p className="chat-run-notice" role="status">{notice}</p>}
          {isHome ? (
            <EmptyVerificationState
              onSendMessage={handleSendMessage}
              recentSessions={recentSessions}
              onSelectSession={handleSelectSession}
              disabled={isLoading}
              onToggleSidebar={() => {
                if (typeof window !== 'undefined' && window.innerWidth <= 768) {
                  setIsMobileSidebarOpen(!isMobileSidebarOpen)
                } else {
                  setSidebarCollapsed(!sidebarCollapsed)
                }
              }}
              onOpenSettings={() => setIsSettingsOpen(true)}
              onOpenCreateFlow={showFlowNotice}
              onOpenAuth={showAuthNotice}
              user={null}
            />
          ) : (
            <div className="active-conversation-layout">
              <Conversation
                messages={activeSession.messages}
                isLoading={isLoading}
                onOpenSource={handleOpenSource}
              />
              <div className="chat-history-controls">
                <span>Page-only history · {attemptCount(activeSession)}/{PAGE_HISTORY_LIMITS.attemptsPerConversation} attempts in this chat</span>
                <button type="button" disabled={isLoading} onClick={handleRemoveConversation}>Remove this chat</button>
              </div>
              <VerificationComposer
                onSendMessage={handleSendMessage}
                disabled={isLoading}
                isSticky={true}
                textOnly
                placeholder="Ask HalluciGuard to verify an answer…"
              />
            </div>
          )}
        </main>
      </div>

      {/* Appearance Modal */}
      <AppearanceModal
        isOpen={isAppearanceOpen}
        onClose={() => setIsAppearanceOpen(false)}
        theme={theme}
        setTheme={setTheme}
        atmosphere={atmosphere}
        setAtmosphere={setAtmosphere}
        density={density}
        setDensity={setDensity}
      />

      {/* Verification Settings Modal */}
      <SettingsModal
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
      />

      {/* Source Inspection Drawer */}
      <SourceDrawer
        source={activeSource}
        isOpen={isSourceDrawerOpen}
        onClose={() => setIsSourceDrawerOpen(false)}
        onCloseAutoFocus={handleRestoreSourceFocus}
      />

      <style>{`
        .halluciguard-app-shell {
          display: flex;
          width: 100vw;
          height: 100vh;
          overflow: hidden;
          background: var(--bg);
        }

        .chat-workspace-area {
          flex: 1;
          display: flex;
          flex-direction: column;
          height: 100%;
          min-width: 0;
          overflow: hidden;
          position: relative;
        }

        .chat-main-viewport {
          flex: 1;
          display: flex;
          flex-direction: column;
          height: 100vh;
          overflow: hidden;
          position: relative;
        }

        .chat-run-notice {
          z-index: 2;
          margin: 8px 16px;
          background: var(--surface-sunken);
          border: 1px solid var(--border);
          border-radius: 8px;
          padding: 8px 12px;
          color: var(--text-primary);
        }

        .chat-history-controls {
          display: flex;
          flex-wrap: wrap;
          justify-content: center;
          align-items: center;
          gap: 6px 12px;
          padding: 4px 16px;
          color: var(--text-secondary);
          font-size: 11px;
        }

        .chat-history-controls button {
          color: var(--accent);
          text-decoration: underline;
        }

        .chat-history-controls button:disabled {
          opacity: .5;
        }

        .active-conversation-layout {
          flex: 1;
          display: flex;
          flex-direction: column;
          height: 100%;
          overflow: hidden;
        }
      `}</style>
    </div>
  )
}
