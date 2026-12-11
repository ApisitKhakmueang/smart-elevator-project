import { useState, useMemo } from 'react';
import useWebSocket, { ReadyState } from 'react-use-websocket';

// Per-passenger metrics for the current episode, in simulation steps (1 step = 1 floor of travel)
export interface ElevatorMetrics {
  avg_hall_wait: number;
  avg_ride_time: number;
  avg_journey_time: number;
  max_hall_wait: number;
  total_arrivals: number;
  total_delivered: number;
  waiting_hall: number;
  waiting_car: number;
  energy: number;
}

// Traffic multiplier: x1 = 0.2 passenger arrivals per step
export const LOADS = [1, 2, 4] as const;
export type Load = (typeof LOADS)[number];

export interface ElevatorState {
  step: number;
  policy?: string;
  load?: number;
  metrics?: ElevatorMetrics;
  total_score: number;
  elevators: number[];
  directions: number[];
  hall_calls: number[];
  car_calls: number[][]; // per car: passengers bound for each floor (0-indexed)
  reward: number;
  done: boolean;
}

// Changing `load` changes the URL, so the hook reconnects and the backend starts a fresh simulation.
export function useElevatorWebsocket(load: Load = 1) {
  const [data, setData] = useState<ElevatorState | null>(null);

  const wsUrl = useMemo(() => {
    return `${process.env.NEXT_PUBLIC_BACKEND_WEBSOCKET}/ws/step?load=${load}`;
  }, [load]);

  // 🌟 ใช้ onMessage จัดการข้อมูลโดยตรง แทนการใช้ useEffect
  const { readyState, getWebSocket } = useWebSocket(wsUrl, {
    shouldReconnect: () => true,
    reconnectAttempts: 20,
    reconnectInterval: 3000,
    onMessage: (event) => {
      try {
        // แปลงข้อมูล String จาก WebSocket ให้เป็น JSON
        const message: ElevatorState = JSON.parse(event.data);
        
        // 1. ตรวจสอบว่าครบ 200 step หรือยัง
        if (message.step >= 200) {
          console.log("🔄 Reached 200 steps. Forcing WebSocket reconnect...");
          getWebSocket()?.close(); // บังคับตัดการเชื่อมต่อ
          return; // หยุดการทำงานทันที ไม่ต้องเซ็ต State ต่อ
        }
        
        // 2. ถ้ายังไม่ถึง 200 ก็เซ็ตข้อมูลลง State ตามปกติ
        setData(message);
        
      } catch (error) {
        console.error("Failed to parse websocket message", error);
      }
    }
  });

  const isConnected = readyState === ReadyState.OPEN;

  return { data, isConnected };
}