import { useState } from 'react';
import Navbar from './components/Navbar';
import DetectPage from './pages/DetectPage';
import DashboardPage from './pages/DashboardPage';
import MLOpsPage from './pages/MLOpsPage';
import HealthPage from './pages/HealthPage';

export default function App() {
  const [page, setPage] = useState('detect');

  return (
    <div className="min-h-screen bg-gray-50">
      <Navbar active={page} onNav={setPage} />
      <main>
        {page === 'detect'    && <DetectPage />}
        {page === 'dashboard' && <DashboardPage />}
        {page === 'mlops'     && <MLOpsPage />}
        {page === 'health'    && <HealthPage />}
      </main>
    </div>
  );
}
