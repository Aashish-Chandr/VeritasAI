import { Shield, Activity, LayoutDashboard, Cpu } from 'lucide-react';

interface NavbarProps {
  active: string;
  onNav: (page: string) => void;
}

const links = [
  { id: 'detect', label: 'Detect', icon: Shield },
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'mlops', label: 'MLOps Loop', icon: Activity },
  { id: 'health', label: 'System Health', icon: Cpu },
];

export default function Navbar({ active, onNav }: NavbarProps) {
  return (
    <nav className="sticky top-0 z-50 bg-white/80 backdrop-blur-md border-b border-gray-200 shadow-sm">
      <div className="max-w-7xl mx-auto px-6 flex items-center justify-between h-16">
        {/* Logo */}
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-blue-600 flex items-center justify-center">
            <Shield size={16} className="text-white" />
          </div>
          <span className="font-semibold text-gray-900 text-sm tracking-tight">
            DeepGuard <span className="text-blue-600">MLOps</span>
          </span>
        </div>

        {/* Links */}
        <div className="flex items-center gap-1">
          {links.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => onNav(id)}
              className={`flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-sm font-medium transition-all duration-150 ${
                active === id
                  ? 'bg-blue-50 text-blue-700'
                  : 'text-gray-500 hover:text-gray-900 hover:bg-gray-100'
              }`}
            >
              <Icon size={15} />
              {label}
            </button>
          ))}
        </div>

        {/* Status pill */}
        <div className="flex items-center gap-2 text-xs text-gray-500">
          <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
          API Connected
        </div>
      </div>
    </nav>
  );
}
