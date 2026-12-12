import type { SVGProps } from "react";

type IconProps = SVGProps<SVGSVGElement>;

const baseProps: IconProps = {
  width: 16,
  height: 16,
  viewBox: "0 0 16 16",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.5,
  strokeLinecap: "round",
  strokeLinejoin: "round",
  "aria-hidden": true,
};

export function ShieldIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <path d="M8 1.75L13 3.75V7.5C13 10.75 10.85 13.15 8 14.25C5.15 13.15 3 10.75 3 7.5V3.75L8 1.75Z" />
    </svg>
  );
}

export function UploadIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <path d="M8 10.5V2.75" />
      <path d="M5 5.5L8 2.5L11 5.5" />
      <path d="M2.5 11.5V13C2.5 13.41 2.84 13.75 3.25 13.75H12.75C13.16 13.75 13.5 13.41 13.5 13V11.5" />
    </svg>
  );
}

export function TerminalIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <rect x="2" y="2.75" width="12" height="10.5" rx="1.5" />
      <path d="M4.75 6.25L6.75 8L4.75 9.75" />
      <path d="M8.5 9.75H11.25" />
    </svg>
  );
}

export function DownloadIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <path d="M8 2.5V10.25" />
      <path d="M5 7.5L8 10.5L11 7.5" />
      <path d="M2.5 11.75V13C2.5 13.41 2.84 13.75 3.25 13.75H12.75C13.16 13.75 13.5 13.41 13.5 13V11.75" />
    </svg>
  );
}

export function CheckIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <path d="M3.25 8.5L6.25 11.5L12.75 4.75" />
    </svg>
  );
}

export function AlertIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <path d="M8 2.25L14 13H2L8 2.25Z" />
      <path d="M8 6.5V9.25" />
      <path d="M8 11.25H8.01" />
    </svg>
  );
}

export function CopyIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <rect x="5.5" y="5.5" width="8" height="8" rx="1" />
      <path d="M10.5 5.5V3.5C10.5 2.95 10.05 2.5 9.5 2.5H3.5C2.95 2.5 2.5 2.95 2.5 3.5V9.5C2.5 10.05 2.95 10.5 3.5 10.5H5.5" />
    </svg>
  );
}

export function CloseIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <path d="M4 4L12 12" />
      <path d="M12 4L4 12" />
    </svg>
  );
}

export function ChevronDownIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <path d="M4 6L8 10L12 6" />
    </svg>
  );
}

export function SlidersIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <path d="M2.5 4.5H13.5" />
      <path d="M2.5 8H13.5" />
      <path d="M2.5 11.5H13.5" />
      <circle cx="5.5" cy="4.5" r="1.25" fill="#11141A" />
      <circle cx="10.5" cy="8" r="1.25" fill="#11141A" />
      <circle cx="6.5" cy="11.5" r="1.25" fill="#11141A" />
    </svg>
  );
}

export function PlusIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <path d="M8 3V13" />
      <path d="M3 8H13" />
    </svg>
  );
}

export function DiffIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <path d="M4.5 3.5V12.5" />
      <path d="M2.75 5.25H6.25" />
      <path d="M2.75 10.75H6.25" />
      <path d="M11.5 3.5V12.5" />
      <path d="M9.75 8H13.25" />
    </svg>
  );
}

export function ArrowRightIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <path d="M2.75 8H13" />
      <path d="M9.25 4.5L12.75 8L9.25 11.5" />
    </svg>
  );
}

export function GitHubIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <path d="M6.2 12.9C4.1 12.35 2.75 10.4 2.75 8.1C2.75 5.3 4.95 3 7.7 3H8.3C11.05 3 13.25 5.3 13.25 8.1C13.25 10.4 11.9 12.35 9.8 12.9" />
      <path d="M6.2 12.9V13.9C6.2 14.5 6.6 14.75 7.1 14.55" />
      <path d="M9.8 12.9V13.9C9.8 14.5 9.4 14.75 8.9 14.55" />
      <path d="M6.2 11.15C5.35 10.9 4.75 10.3 4.6 9.55" />
    </svg>
  );
}

export function LogOutIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <path d="M6.25 13.25H3.5C3.09 13.25 2.75 12.91 2.75 12.5V3.5C2.75 3.09 3.09 2.75 3.5 2.75H6.25" />
      <path d="M10.5 11L13.5 8L10.5 5" />
      <path d="M6.5 8H13.5" />
    </svg>
  );
}

export function UserIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <circle cx="8" cy="5.5" r="2.75" />
      <path d="M2.75 13.5C2.75 11.15 4.85 9.75 8 9.75C11.15 9.75 13.25 11.15 13.25 13.5" />
    </svg>
  );
}

export function LockIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <rect x="3.25" y="7" width="9.5" height="6.25" rx="1.25" />
      <path d="M5.5 7V5.25C5.5 3.87 6.62 2.75 8 2.75C9.38 2.75 10.5 3.87 10.5 5.25V7" />
      <path d="M8 9.5V10.75" />
    </svg>
  );
}

export function LayersIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <path d="M8 2.5L13.25 5.25L8 8L2.75 5.25L8 2.5Z" />
      <path d="M2.75 8L8 10.75L13.25 8" />
      <path d="M2.75 10.75L8 13.5L13.25 10.75" />
    </svg>
  );
}

export function FileIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <path d="M4 2.75H9.25L12.25 5.75V13.25H4V2.75Z" />
      <path d="M9 2.75V6H12.25" />
      <path d="M6 8.5H10.25" />
      <path d="M6 10.75H9" />
    </svg>
  );
}

export function ServerIcon(props: IconProps) {
  return (
    <svg {...baseProps} {...props}>
      <rect x="2.75" y="2.75" width="10.5" height="4.25" rx="1" />
      <rect x="2.75" y="9" width="10.5" height="4.25" rx="1" />
      <path d="M5 4.9H5.01" />
      <path d="M5 11.15H5.01" />
      <path d="M8 4.9H11" />
      <path d="M8 11.15H11" />
    </svg>
  );
}
