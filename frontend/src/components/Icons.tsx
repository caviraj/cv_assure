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
