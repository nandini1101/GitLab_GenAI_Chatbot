import React, { useState, useRef, useEffect } from 'react';
import axios from 'axios';
import './Ragpage.css';
import { FaUserCircle, FaFileUpload, FaCog, FaPlus, FaChevronDown, FaChevronUp, FaCheckCircle, FaTimesCircle, FaComments, FaBrain, FaDatabase } from 'react-icons/fa';
import { ImSpinner2 } from 'react-icons/im';

const RagWebsite = ({ user, onLogout }) => {
    const [activeTab, setActiveTab] = useState('chat'); // Default to chat
    const [file, setFile] = useState(null);
    const [newFile, setNewFile] = useState(null);
    const [isTrained, setIsTrained] = useState(true); // Default to true as ingestion is automated
    const [isCheckingTraining, setIsCheckingTraining] = useState(false);
    const [isSyncing, setIsSyncing] = useState(false);
    const [question, setQuestion] = useState('');
    const [chatHistory, setChatHistory] = useState([]);
    const [isLoading, setIsLoading] = useState(false);
    const [uploadedFiles, setUploadedFiles] = useState([]);
    const chatBoxRef = useRef(null);
    const [modal, setModal] = useState({ open: false, message: '' });
    const [toast, setToast] = useState({ open: false, message: '' });
    const [actionLoading, setActionLoading] = useState({ open: false, message: '' });
    const [user_con, setUserCon] = useState(null);

    var url = 'http://localhost:5000/'
    //var url = 'https://ethikssolutions.in/api/'


    // Check if model is trained on component mount
    useEffect(() => {
        checkModelTraining();
    }, []);

    useEffect(() => {
        // load from localStorage when component mounts
        const stored = localStorage.getItem("user");
        if (stored) {
            setUserCon(JSON.parse(stored));
        }
    }, []);


    // Check if model is trained (Optional, but kept for status indicator)
    const checkModelTraining = async () => {
        try {
            const response = await axios.get(url + 'isModelTrained');
            setIsTrained(response.data.isTrained);
        } catch (error) {
            console.error('Error checking model training status:', error);
            setIsTrained(true); // Fallback to true, backend will auto-sync
        } finally {
            setIsCheckingTraining(false);
        }
    };

    // Function to handle initial file upload
    const handleFileUpload = (e) => {
        console.log("Train file uploaded")
        const selectedFile = e.target.files[0];
        setFile(selectedFile);
        if (selectedFile) {
            setUploadedFiles([{ name: selectedFile.name, size: selectedFile.size, type: 'initial' }]);
        }
    };

    // Function to handle new file upload for adding more data
    const handleNewFileUpload = (e) => {
        console.log("New Train file uploaded")
        const selectedFile = e.target.files[0];
        setNewFile(selectedFile);
    };

    // Helper to get current time as HH:MM
    const getTime = () => {
        const now = new Date();
        return now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    };

    // GitLab Sync process (now automated in backend, but keeping logic for potential manual refresh if needed)
    const handleGitLabSync = async () => {
        // ... kept for potential internal use but UI removed ...
    };

    // Auto-scroll chat to bottom when chatHistory or isLoading changes
    useEffect(() => {
        if (chatBoxRef.current) {
            chatBoxRef.current.scrollTop = chatBoxRef.current.scrollHeight;
        }
    }, [chatHistory, isLoading]);

    // Function to handle question submission
    const handleAsk = async () => {
        // Removed !isTrained block as ingestion is automated
        if (!question.trim()) return;

        const userMessage = {
            user: 'You',
            message: question,
            type: 'user',
            time: getTime(),
        };
        const orgName = user_con?.organization || "Bot";
        setChatHistory([...chatHistory, userMessage]);
        setIsLoading(true);
        setQuestion('');
        try {
            const response = await axios.post(url + 'ask', { question });
            const botMessage = {
                user: orgName,
                message: response.data.answer || 'No answer received.',
                type: 'bot',
                time: getTime(),
            };
            setChatHistory(prev => [...prev, botMessage]);
        } catch (error) {
            const botMessage = {
                user: orgName,
                message: 'An error occurred while asking the question. Please try again.',
                type: 'bot',
                time: getTime(),
            };
            setChatHistory(prev => [...prev, botMessage]);
        } finally {
            setIsLoading(false);
        }
    };

    // Format file size
    const formatFileSize = (bytes) => {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    };

    // Navigation tabs
    const tabs = [
        { id: 'chat', label: 'Chat', icon: FaComments }
    ];

    return (
        <>
            {/* Action Loading Overlay */}
            {actionLoading.open && (
                <div className="modal-overlay">
                    <div className="modal-card" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
                        <ImSpinner2 className="spinner" size={40} />
                        <p style={{ marginTop: '1.5rem', fontWeight: 500 }}>{actionLoading.message}</p>
                    </div>
                </div>
            )}

            {/* Modal for errors */}
            {modal.open && (
                <div className="modal-overlay">
                    <div className="modal-card">
                        <p>{modal.message}</p>
                        <button onClick={() => setModal({ open: false, message: '' })}>Close</button>
                    </div>
                </div>
            )}

            {/* Toast for success */}
            {toast.open && (
                <div className="toast">
                    {toast.message}
                    <button onClick={() => setToast({ open: false, message: '' })}>×</button>
                </div>
            )}
            <div className="app-container">
                {/* Header */}
                <div className="header">
                    <div className="logo-section">
                        <img src="/src/assets/book.gif" alt="GitLab Assistant Logo" className="header-logo" />
                        <h1>GitLab Assistant</h1>
                    </div>
                    <div className="header-right">
                        <div className="status-indicator">
                            <FaCheckCircle className="status-icon success" />
                            <span>System Ready</span>
                        </div>
                    </div>
                </div>

                {/* Navigation Bar */}
                <nav className="navigation-bar">
                    {tabs.map(tab => {
                        const IconComponent = tab.icon;
                        return (
                            <button
                                key={tab.id}
                                className={`nav-tab ${activeTab === tab.id ? 'active' : ''}`}
                                onClick={() => setActiveTab(tab.id)}
                            >
                                <IconComponent />
                                <span>{tab.label}</span>
                            </button>
                        );
                    })}
                </nav>

                {/* Content Area */}
                <div className="content-area">
                    {/* Chat Section */}
                    {activeTab === 'chat' && (
                        <div className="chat-section">
                            {isCheckingTraining ? (
                                <div className="loading-container">
                                    <ImSpinner2 className="spinner" size={40} />
                                    <p>Checking model status...</p>
                                </div>
                            ) : (
                                <div className="card chat-card">
                                    <div className="chat-box" ref={chatBoxRef}>
                                        {chatHistory.length === 0 && (
                                            <div className="welcome-message">
                                                <img src="/src/assets/chat.png" alt="GitLab Assistant Logo" className="welcome-logo" />
                                                <h3>Welcome to GitLab Handbook Assistant!</h3>
                                                <p>Ask me anything about GitLab's Handbook or Direction. I'm ready to help!</p>
                                            </div>
                                        )}
                                        {chatHistory.map((chat, index) => (
                                            <div
                                                key={index}
                                                className={`chat-message ${chat.type === 'user' ? 'user-message' : 'bot-message'}`}
                                            >
                                                {chat.type === 'user' && (
                                                    <div className="avatar">
                                                        <FaUserCircle size={32} />
                                                    </div>
                                                )}
                                                <div className={`chat-bubble ${chat.type}-message`}>
                                                    <div className="chat-meta">
                                                        <strong>{chat.user}</strong>
                                                        <span className="chat-time">{chat.time}</span>
                                                    </div>
                                                    <div className="chat-content">{chat.message}</div>
                                                </div>
                                            </div>
                                        ))}
                                        {isLoading && (
                                            <div className="chat-message bot-message">
                                                <div className="chat-bubble bot-message">
                                                    <div className="chat-meta">
                                                        <strong>{user_con?.organization ? `${user_con.organization}` : 'Bot'}</strong>
                                                        <span className="chat-time">{getTime()}</span>
                                                    </div>
                                                    <span className="loading-dots"><span>.</span><span>.</span><span>.</span></span>
                                                </div>
                                            </div>
                                        )}
                                    </div>
                                    <div className="input-section">
                                        <input
                                            type="text"
                                            value={question}
                                            style={{ color: 'black' }}
                                            onChange={(e) => setQuestion(e.target.value)}
                                            placeholder="Type your question here..."
                                            className="question-input"
                                            onKeyDown={e => { if (e.key === 'Enter') handleAsk(); }}
                                            disabled={actionLoading.open}
                                        />
                                        <button
                                            onClick={handleAsk}
                                            className="ask-button"
                                            title="Send"
                                            disabled={actionLoading.open || !question.trim()}
                                        >
                                            <svg width="24" height="24" viewBox="0 0 24 24">
                                                <path fill="currentColor" d="M2 21l21-9-21-9v7l15 2-15 2z" />
                                            </svg>
                                        </button>
                                    </div>
                                </div>
                            )}
                        </div>
                    )}

                </div>
            </div>
        </>
    );
};

export default RagWebsite;
