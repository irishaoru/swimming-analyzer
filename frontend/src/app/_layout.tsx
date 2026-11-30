import { Tabs } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import { SymbolView } from 'expo-symbols';

export default function RootLayout() {
  return (
    <>
      <StatusBar style="light" />
      <Tabs screenOptions={{
        headerShown: false,
        sceneStyle: { backgroundColor: '#121614' },
        tabBarActiveTintColor: '#ddf78a',
        tabBarInactiveTintColor: '#a6afa7',
        tabBarStyle: { backgroundColor: '#191e1b', borderTopColor: '#323b34' },
        tabBarLabelStyle: { fontWeight: '600', fontSize: 11 },
      }}>
        <Tabs.Screen name="index" options={{
          title: 'Home',
          tabBarIcon: ({ color, focused }) => (
            <SymbolView name={{ ios: focused ? 'house.fill' : 'house', android: 'home', web: 'home' }}
              tintColor={color} size={23} />
          ),
        }} />
        <Tabs.Screen name="analyze" options={{
          title: 'Analyze',
          tabBarIcon: ({ color }) => (
            <SymbolView name={{ ios: 'viewfinder', android: 'center_focus_strong', web: 'center_focus_strong' }}
              tintColor={color} size={24} />
          ),
        }} />
        <Tabs.Screen name="guide" options={{
          title: 'Guide',
          tabBarIcon: ({ color, focused }) => (
            <SymbolView name={{ ios: focused ? 'book.fill' : 'book', android: 'menu_book', web: 'menu_book' }}
              tintColor={color} size={23} />
          ),
        }} />
      </Tabs>
    </>
  );
}
