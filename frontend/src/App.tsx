import React, { useState, useRef } from 'react';
import { Upload, Send, FileText, Loader2, CheckCircle, XCircle, Database, MessageSquare, Clock, Image, Table } from 'lucide-react';

interface Source {
  content: string;
  chunk_id: number;
  has_tables?: boolean;
  has_images?: boolean;
}

interface QueryResponse {
  answer: string;
  sources: Source[];
  processing_time: number;
}

interface IngestResponse {
  message: string;
  filename: string;
  chunks_created: number;
  processing_time: number;
}

interface Message {
  id: string;
  type: 'user' | 'assistant';
  content: string;
  sources?: Source[];
  timestamp: Date;
  processingTime?: number;
}

const API_BASE_URL = 'http://localhost:8000';

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<'idle' | 'success' | 'error'>('idle');
  const [uploadMessage, setUploadMessage] = useState('');
  
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [isQuerying, setIsQuerying] = useState(false);
  
  const [hasDocuments, setHasDocuments] = useState(false);
  const [chunksIndexed, setChunksIndexed] = useState(0);
  
  const fileInputRef = useRef<HTMLInputElement>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  React.useEffect(() => {
    checkHealth();
  }, []);

  React.useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const checkHealth = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/health`);
      const data = await response.json();
      setHasDocuments(data.vectorstore_loaded);
    } catch (error) {
      console.error('Health check failed:', error);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFile = e.target.files?.[0];
    if (selectedFile && selectedFile.type === 'application/pdf') {
      setFile(selectedFile);
      setUploadStatus('idle');
    } else {
      alert('Please select a PDF file');
    }
  };

  const handleUpload = async () => {
    if (!file) return;

    setIsUploading(true);
    setUploadStatus('idle');
    setUploadMessage('');

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch(`${API_BASE_URL}/ingest`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error('Upload failed');
      }

      const data: IngestResponse = await response.json();
      setUploadStatus('success');
      setUploadMessage(`${data.filename} processed: ${data.chunks_created} chunks indexed in ${data.processing_time.toFixed(2)}s`);
      setHasDocuments(true);
      setChunksIndexed(data.chunks_created);
      setFile(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    } catch (error) {
      setUploadStatus('error');
      setUploadMessage('Failed to upload and process document');
      console.error('Upload error:', error);
    } finally {
      setIsUploading(false);
    }
  };

  const handleQuery = async () => {
    if (!input.trim() || isQuerying || !hasDocuments) return;

    const userMessage: Message = {
      id: Date.now().toString(),
      type: 'user',
      content: input,
      timestamp: new Date(),
    };

    setMessages(prev => [...prev, userMessage]);
    const questionToSend = input;
    setInput('');
    setIsQuerying(true);

    try {
      const response = await fetch(`${API_BASE_URL}/query`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          question: questionToSend,
          top_k: 3,
        }),
      });

      if (!response.ok) {
        throw new Error('Query failed');
      }

      const data: QueryResponse = await response.json();

      const assistantMessage: Message = {
        id: (Date.now() + 1).toString(),
        type: 'assistant',
        content: data.answer,
        sources: data.sources,
        timestamp: new Date(),
        processingTime: data.processing_time,
      };

      setMessages(prev => [...prev, assistantMessage]);
    } catch (error) {
      const errorMessage: Message = {
        id: (Date.now() + 1).toString(),
        type: 'assistant',
        content: 'Sorry, I encountered an error processing your question. Please try again.',
        timestamp: new Date(),
      };
      setMessages(prev => [...prev, errorMessage]);
      console.error('Query error:', error);
    } finally {
      setIsQuerying(false);
    }
  };

  const handleKeyPress = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleQuery();
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 to-slate-100">
      <header className="bg-white border-b border-slate-200 shadow-sm">
        <div className="max-w-7xl mx-auto px-4 py-4 sm:px-6 lg:px-8">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="bg-gradient-to-br from-blue-500 to-purple-600 p-2 rounded-lg">
                <Database className="w-6 h-6 text-white" />
              </div>
              <div>
                <h1 className="text-2xl font-bold text-slate-900">Multimodal RAG System</h1>
                <p className="text-sm text-slate-600">AI-powered document analysis</p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              {hasDocuments && (
                <div className="flex items-center gap-2 px-3 py-1.5 bg-green-50 border border-green-200 rounded-lg">
                  <CheckCircle className="w-4 h-4 text-green-600" />
                  <span className="text-sm font-medium text-green-700">
                    {chunksIndexed} chunks indexed
                  </span>
                </div>
              )}
            </div>
          </div>
        </div>
      </header>

      <div className="max-w-7xl mx-auto px-4 py-6 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-1">
            <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-6">
              <div className="flex items-center gap-2 mb-4">
                <Upload className="w-5 h-5 text-blue-600" />
                <h2 className="text-lg font-semibold text-slate-900">Upload Document</h2>
              </div>

              <div className="space-y-4">
                <div
                  className="border-2 border-dashed border-slate-300 rounded-lg p-8 text-center hover:border-blue-400 transition-colors cursor-pointer"
                  onClick={() => fileInputRef.current?.click()}
                >
                  <FileText className="w-12 h-12 text-slate-400 mx-auto mb-3" />
                  <p className="text-sm text-slate-600 mb-1">
                    {file ? file.name : 'Click to select PDF'}
                  </p>
                  <p className="text-xs text-slate-500">
                    Supports text, tables, and images
                  </p>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".pdf"
                    onChange={handleFileChange}
                    className="hidden"
                  />
                </div>

                <button
                  onClick={handleUpload}
                  disabled={!file || isUploading}
                  className="w-full bg-gradient-to-r from-blue-600 to-purple-600 text-white py-3 rounded-lg font-medium hover:from-blue-700 hover:to-purple-700 disabled:opacity-50 disabled:cursor-not-allowed transition-all flex items-center justify-center gap-2"
                >
                  {isUploading ? (
                    <>
                      <Loader2 className="w-5 h-5 animate-spin" />
                      Processing...
                    </>
                  ) : (
                    <>
                      <Upload className="w-5 h-5" />
                      Upload & Process
                    </>
                  )}
                </button>

                {uploadStatus !== 'idle' && (
                  <div
                    className={`p-3 rounded-lg flex items-start gap-2 ${
                      uploadStatus === 'success'
                        ? 'bg-green-50 border border-green-200'
                        : 'bg-red-50 border border-red-200'
                    }`}
                  >
                    {uploadStatus === 'success' ? (
                      <CheckCircle className="w-5 h-5 text-green-600 flex-shrink-0 mt-0.5" />
                    ) : (
                      <XCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
                    )}
                    <p
                      className={`text-sm ${
                        uploadStatus === 'success' ? 'text-green-700' : 'text-red-700'
                      }`}
                    >
                      {uploadMessage}
                    </p>
                  </div>
                )}
              </div>

              <div className="mt-6 pt-6 border-t border-slate-200">
                <h3 className="text-sm font-semibold text-slate-700 mb-3">Features</h3>
                <div className="space-y-2">
                  <div className="flex items-center gap-2 text-sm text-slate-600">
                    <FileText className="w-4 h-4 text-blue-500" />
                    <span>Text extraction</span>
                  </div>
                  <div className="flex items-center gap-2 text-sm text-slate-600">
                    <Table className="w-4 h-4 text-purple-500" />
                    <span>Table parsing</span>
                  </div>
                  <div className="flex items-center gap-2 text-sm text-slate-600">
                    <Image className="w-4 h-4 text-pink-500" />
                    <span>Image analysis</span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div className="lg:col-span-2">
            <div className="bg-white rounded-xl shadow-sm border border-slate-200 flex flex-col h-[calc(100vh-200px)]">
              <div className="flex items-center gap-2 px-6 py-4 border-b border-slate-200">
                <MessageSquare className="w-5 h-5 text-blue-600" />
                <h2 className="text-lg font-semibold text-slate-900">Query Assistant</h2>
              </div>

              <div className="flex-1 overflow-y-auto p-6 space-y-4">
                {messages.length === 0 ? (
                  <div className="text-center py-12">
                    <div className="bg-gradient-to-br from-blue-50 to-purple-50 rounded-full w-20 h-20 flex items-center justify-center mx-auto mb-4">
                      <MessageSquare className="w-10 h-10 text-blue-600" />
                    </div>
                    <h3 className="text-lg font-semibold text-slate-900 mb-2">
                      {hasDocuments ? 'Ready to Answer' : 'Upload a Document'}
                    </h3>
                    <p className="text-slate-600 max-w-md mx-auto">
                      {hasDocuments
                        ? 'Ask questions about your document. I can help you understand text, tables, and images.'
                        : 'Upload a PDF document to start asking questions.'}
                    </p>
                  </div>
                ) : (
                  messages.map((message) => (
                    <div
                      key={message.id}
                      className={`flex ${message.type === 'user' ? 'justify-end' : 'justify-start'}`}
                    >
                      <div
                        className={`max-w-[85%] rounded-2xl px-4 py-3 ${
                          message.type === 'user'
                            ? 'bg-gradient-to-r from-blue-600 to-purple-600 text-white'
                            : 'bg-slate-100 text-slate-900'
                        }`}
                      >
                        <p className="text-sm leading-relaxed whitespace-pre-wrap">
                          {message.content}
                        </p>

                        {message.sources && message.sources.length > 0 && (
                          <div className="mt-3 pt-3 border-t border-slate-200 space-y-2">
                            <p className="text-xs font-semibold text-slate-700 mb-2">
                              Sources ({message.sources.length})
                            </p>
                            {message.sources.map((source, idx) => (
                              <div
                                key={idx}
                                className="bg-white rounded-lg p-3 border border-slate-200"
                              >
                                <div className="flex items-center gap-2 mb-1">
                                  <span className="text-xs font-medium text-slate-600">
                                    Chunk {source.chunk_id}
                                  </span>
                                  {source.has_tables && (
                                    <span className="text-xs bg-purple-100 text-purple-700 px-2 py-0.5 rounded">
                                      Tables
                                    </span>
                                  )}
                                  {source.has_images && (
                                    <span className="text-xs bg-pink-100 text-pink-700 px-2 py-0.5 rounded">
                                      Images
                                    </span>
                                  )}
                                </div>
                                <p className="text-xs text-slate-600 line-clamp-2">
                                  {source.content}
                                </p>
                              </div>
                            ))}
                          </div>
                        )}

                        {message.processingTime && (
                          <div className="flex items-center gap-1 mt-2 text-xs text-slate-500">
                            <Clock className="w-3 h-3" />
                            <span>{message.processingTime.toFixed(2)}s</span>
                          </div>
                        )}
                      </div>
                    </div>
                  ))
                )}
                <div ref={messagesEndRef} />
              </div>

              <div className="border-t border-slate-200 p-4">
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyPress={handleKeyPress}
                    placeholder={
                      hasDocuments
                        ? 'Ask a question about your document...'
                        : 'Upload a document first...'
                    }
                    disabled={!hasDocuments || isQuerying}
                    className="flex-1 px-4 py-3 border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent disabled:bg-slate-50 disabled:cursor-not-allowed"
                  />
                  <button
                    onClick={handleQuery}
                    disabled={!input.trim() || !hasDocuments || isQuerying}
                    className="bg-gradient-to-r from-blue-600 to-purple-600 text-white px-6 py-3 rounded-lg font-medium hover:from-blue-700 hover:to-purple-700 disabled:opacity-50 disabled:cursor-not-allowed transition-all flex items-center gap-2"
                  >
                    {isQuerying ? (
                      <Loader2 className="w-5 h-5 animate-spin" />
                    ) : (
                      <Send className="w-5 h-5" />
                    )}
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}